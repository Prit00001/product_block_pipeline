import csv
import io
import re
import subprocess
from collections import defaultdict
from PIL import Image

RULES = {
    'Date and batch': r'best before|batch (?:no|number)|expir(?:es|y)|lot (?:no|number)',
    'Storage': r'stor(?:e|age)\b|keep refrigerated|keep out of',
    'Warnings': r'consult|medication|medical conditions|pregnant|warning|caution|food supplements should|contains vitamin a',
    'Allergens': r'allergen|allergy|may contain|^contains\s*:',
    'Dietary suitability': r'vegetarian|vegan friendly|suitable for vegans|gluten.free',
    'Directions': r'recommended intake|directions|swallow|daily with water|intake should|serving instructions|how to use',
    'Audience': r'who is this for|anyone experiencing|suitable for ages',
    'Composition table': r'product information|nutrition|typical values|per (?:100|daily dose)|%\s*(?:nrv|dv)|nutrient reference|equivalent|^vitamin\s+[abcedk]\d*\b|\d\s*(?:mg|[µμu]g|kcal)\b',
    'Ingredients': r'ingredients?\s*:',
    'Formulation': r'^what is|tablet formulation containing',
    'Benefit claims': r'why is ours better|benefits|helps? (?:maintain|support)',
    'Product purpose': r'formulation specially|developed to support',
    'Pack description': r'day supply|net (weight|wt)|botanical food',
    'Contact': r'www\.|\.com\b|\+\d{1,3}\s|customer (care|service)',
    'Address': r'p\.?\s*o\.? box|manufactured by|distributed by|boulevard|registered office',
    'Appearance note': r'colou?r of the tablets|actual size|tablets shown',
    'Recycling': r'recycl',
    'Price': r'\bmrp\b|retail price|\$\s*\d',
}
LABELS = ['Product name', *RULES, 'Other text']

def classify(text):
    return next((label for label, pattern in RULES.items() if re.search(pattern, text, re.I)), None)

def bounds(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]

def detect(image):
    w,h = image.size
    scale = min(2, 2600 / max(w,h))
    ow,oh = max(1,round(w*scale)),max(1,round(h*scale))
    buf = io.BytesIO()
    image.resize((ow,oh),Image.Resampling.LANCZOS).save(buf,format='PNG')
    run = subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','3','tsv'],
                         input=buf.getvalue(),capture_output=True,timeout=100,check=True)
    rows = defaultdict(list)
    for r in csv.DictReader(io.StringIO(run.stdout.decode()),delimiter='\t',quoting=csv.QUOTE_NONE):
        if r['level']!='5' or not r['text'].strip(): continue
        x,y,dx,dy = (int(r[k]) for k in ('left','top','width','height'))
        box = [int(x*w/ow),int(y*h/oh),min(w,round((x+dx)*w/ow)),min(h,round((y+dy)*h/oh))]
        key = tuple(r[k] for k in ('block_num','par_num','line_num'))
        rows[key].append((r['text'],box))
    groups=[]
    for key, words in rows.items():
        line=' '.join(t for t,_ in words)
        box=bounds([b for _,b in words])
        label=classify(line)
        prev=groups[-1] if groups else None
        if not label and not groups and box[1]<h*.16: label='Product name'
        # Continue wrapped text and close, left-aligned OCR paragraphs.
        if prev:
            p=prev['last']
            aligned=abs(box[0]-p[0])<max(10,.028*w)
            nearby=-2 <= box[1]-p[3] <= max(6,(p[3]-p[1])*.9)
            same_par=key[:2]==prev['key'][:2]
            if (same_par or (aligned and nearby)) and (not label or label==prev['label'] or prev['label']=='Other text'):
                if label: prev['label']=label
                prev.update(box=bounds([box,prev['box']]),last=box,key=key,text=prev['text']+'\n'+line)
                continue
        groups.append(dict(box=box,last=box,key=key,label=label or 'Other text',text=line))
    # Join adjacent columns/sections of a shared composition table, without
    # swallowing intervening unrelated text.
    tables=[g for g in groups if g['label']=='Composition table']
    for i,a in enumerate(tables):
        if a not in groups: continue
        for b in tables[i+1:]:
            if b not in groups: continue
            x,y,r,d=a['box']; X,Y,R,D=b['box']
            if max(X-r,x-R,0)>.09*w or max(Y-d,y-D,0)>.03*h: continue
            merged=bounds([a['box'],b['box']])
            if any(g is not a and g is not b and g['label']!='Composition table' and
                   merged[0] <= (g['box'][0]+g['box'][2])/2 <= merged[2] and
                   merged[1] <= (g['box'][1]+g['box'][3])/2 <= merged[3] for g in groups): continue
            a.update(box=merged,text=a['text']+'\n'+b['text'])
            groups.remove(b)
    return [{k:g[k] for k in ('box','label','text')} for g in groups]
