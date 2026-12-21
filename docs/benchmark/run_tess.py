import os
HERE=os.path.dirname(os.path.abspath(__file__))
import sys,json,time,subprocess,tempfile,csv,io; sys.path.insert(0,HERE)
from common import *
def run(path,psm):
    o=subprocess.run(['tesseract',path,'stdout','--psm',str(psm),'tsv'],capture_output=True,text=True).stdout
    lines={}
    for r in csv.DictReader(io.StringIO(o),delimiter='\t',quoting=csv.QUOTE_NONE):
        if r['level']!='5' or not (r['text'] or '').strip() or float(r['conf'])<0: continue
        k=(r['block_num'],r['par_num'],r['line_num']); x,y,w,h=(int(r[q]) for q in('left','top','width','height'))
        d=lines.setdefault(k,dict(box=[x,y,x+w,y+h],words=[],confs=[]))
        d['box']=[min(d['box'][0],x),min(d['box'][1],y),max(d['box'][2],x+w),max(d['box'][3],y+h)]; d['words'].append(r['text']); d['confs'].append(float(r['conf'])/100)
    return [dict(box=d['box'],text=' '.join(d['words']),conf=sum(d['confs'])/len(d['confs'])) for d in lines.values()]
for psm in (3,11):
    res={}
    for n in PICK:
        im=load(n); p=OUT+'/_t.png'; im.save(p); t=time.time(); L=run(p,psm)
        res[n]=dict(size=im.size,sec=time.time()-t,lines=L); print('tess',psm,n,len(L),flush=True)
    json.dump(res,open(OUT+f'/tess{psm}.json','w'))
