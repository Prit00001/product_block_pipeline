"""Generate semantic candidates from OCR lines and their page geometry."""
import re
from statistics import median

from detector import bounds
from ingredients import HOLDER, LICENCE, ingredient_label, ingredient_spans

HEADINGS={
 'Directions': r'suggested (?:use|intake)|recommended (?:intake|dose|use)|directions|how to use|instructions (?:for|of) use|instructions:|dosage|method of (?:intake|use)|take (?:one|two|1|2|a) (?:tablet|capsule|softgel)|adults? and children over',
 'Ingredients':r'(?:active |other |full )?ingredients?|each (?:tablet|capsule|softgel|serving|sachet) (?:contains|provides)',
 'Allergens':r'allergen(?:s| information| advice| warning)?|contains(?=\s*:)',
 'Storage':r'storage|store in|keep refrigerated|precautions? for storage|(?:medicines|this) should not be disposed|dispose of',
 'Date and batch':r'expiry|best before|batch (?:no|number)|expiration|lot (?:no|number)|mfg\.? ?date|exp\.? ?date|use by',
 'Warnings':r'caution|warnings?|precautions?|food supplements should not|precautions? for intake|do not exceed|do not use (?:if|after)|keep out of (?:the )?(?:sight and )?reach|reporting of side effects|side effects|if symptoms persist|stop use|seek medical|consult your (?:doctor|physician|pharmacist)',
 'Address':r'manufactured (?:in .*? )?for|manufactured by|distributed by|imported by|manufacturers?|distributors?|packed (?:by|for)|marketed by|imported for',
 'Composition table':r'nutrition(?:al)?\s*(?:facts|information|values)|supplement facts|product information|typical values|amount per|per 100\s*(?:g|ml)\b',
 'Audience':r'who is this for',
 'Formulation':r'what is',
 'Benefit claims':r'why is|(?:key )?benefits',
 'Manufacturing claim':r'formulated by',
 'Origin':r'made in|manufactured in|product of',
 'Contact':r'www\.|https?://|contact us|customer cent(?:er|re)',
 'Pack description':r'packing material|inner backing material',
}
# This OCR often drops the space between printed words ("Customercenter",
# "Innerbackingmaterial"), so a heading must match with or without it.
# This OCR drops the spaces between printed words, so a heading must match
# with or without them ("Customercenter", "Directionsforuse:") and may run
# straight into the sentence it introduces. Nothing may follow the heading,
# because on a real label the word after it is the text it heads.
PATTERNS=[(label,re.compile(r'^\W*(?:'+pattern.replace(' ',r'\s*')+r')',re.I))
          for label,pattern in HEADINGS.items()]
MEASUREMENT=re.compile(r'^\s*\d[\d,.]*\s*(?:mg|μg|µg|mcg|kcal|%|g\b)',re.I)

def category(t):
    t=t.strip()
    if HOLDER.match(t):
        return 'Authorisation holder'
    if LICENCE.match(t):
        return 'Licence number'
    if label := ingredient_label(t):
        return label
    for label,pat in PATTERNS:
        if pat.search(t):return label
    if re.search(r'^\d+\s*(?:tablets|capsules|servings|g\b|ml\b)|^food supplement|^dietary supplement|^net (?:wt|weight)',t,re.I): return 'Pack description'
    if re.search(r'vegan|vegetarian|gluten[ -]?free|non[ -]?gmo',t,re.I):return 'Dietary suitability'
    if re.search(r'^for (?:women|men)\b',t,re.I):return 'Product purpose'
    if re.search(r'^gmp\b|^certified',t,re.I):return 'Certification'
    if re.search(r'recycl',t,re.I):return 'Recycling'
    return None

def layout(lines,tables,w,h):
    spans=ingredient_spans(lines)
    used={i for _, ids in spans for i in ids}
    lines=[dict(line,label=category(line['text'])) for i,line in enumerate(lines) if i not in used]
    lines.sort(key=lambda l:(l['box'][1],l['box'][0]))
    typical=median((l['box'][3]-l['box'][1] for l in lines),) if lines else 1
    for i,l in enumerate(lines):
        x,y,r,d=l['box']; text=l['text']
        if re.search(r'^\s*\d+(?:\.\d+)?\s*(?:mg|[µμu]g|mcg|iu)\s*$',text,re.I):
            if any(b['label']=='Product name' and 0<=y-b['box'][3]<(b['box'][3]-b['box'][1]) for b in lines[:i]):l['label']='Product name'
        if l['label']:continue
        if re.search(r'\bSMUG\b|^supplements$',text,re.I) and y<h*.52:l['label']='Brand'
        elif d-y>max(typical*1.8,h*.033) and y<h*.67 and len(text)<70:l['label']='Product name'
    result=[]
    for l in lines:
        x,y,r,d=l['box']; height=d-y;label=l['label']
        options=[]
        for prev in result:
            a,b,c,e=prev['last']; pheight=e-b
            same_row=abs((y+d)-(b+e))<max(height,pheight)*.9
            gap=y-e
            overlap=min(r,c)-max(x,a)
            horizontal=max(x-c,a-r,0)
            if label and label!=prev['label']:continue
            if label=='Composition table' and prev['label']=='Composition table' and gap>max(typical*2,h*.025):continue
            if same_row and horizontal<=max(typical*1.5,w*.018) and label and overlap<min(r-x,c-a)*.4:
                options.append((horizontal+typical*.3,prev))
            elif -.38*max(height,pheight)<=gap<=max(typical*.95,min(height,pheight)*1.05) and overlap>=.27*min(r-x,c-a):
                if label is None and prev['label'] in ('Brand','Pack description','Origin','Product name','Recycling','Certification','Dietary suitability'):continue
                if label is None and max(height,pheight)>2*min(height,pheight):continue
                if label is None and abs(x-a)>max(typical*2,w*.055) and prev['label']!='Composition table':continue
                options.append((abs(gap)+abs(x-a)*.16,prev))
        if options:
            prev=min(options,key=lambda q:q[0])[1]
            prev.update(box=bounds([prev['box'],l['box']]),last=l['box'],text=prev['text']+'\n'+l['text'])
        else:
            result.append(dict(box=l['box'],last=l['box'],label=label or 'Other text',text=l['text']))
    return sorted(tables+[block for block,_ in spans]+[{k:v for k,v in o.items() if k!='last'} for o in result],key=lambda o:(o['box'][1],o['box'][0]))
