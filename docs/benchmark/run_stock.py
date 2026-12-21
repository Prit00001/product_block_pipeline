"""Baseline: RapidOCR exactly as it comes out of the box (default models, default call),
so the gain from our own reader swap, preprocessing and grouping can be told apart."""
import os,sys,json,time,logging
HERE=os.path.dirname(os.path.abspath(__file__)); logging.disable(logging.INFO)
sys.path.insert(0,HERE)
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from common import PICK,load,OUT
engine=RapidOCR(); res={}
for n in PICK:
    im=load(n); t=time.time(); out,_=engine(np.ascontiguousarray(np.asarray(im)[:,:,::-1]))
    lines=[]
    for row in out or []:
        p=np.array(row[0]); x,y=np.maximum(np.floor(p.min(0)).astype(int),0); r,d=np.ceil(p.max(0)).astype(int)
        lines.append(dict(box=[int(x),int(y),int(r),int(d)],text=row[1],conf=float(row[2])))
    res[n]=dict(size=im.size,sec=time.time()-t,lines=lines); print('stock',n,len(lines),flush=True)
json.dump(res,open(OUT+'/stock.json','w'))
