import os
HERE=os.path.dirname(os.path.abspath(__file__))
import sys,json,time,logging; logging.disable(logging.INFO)
sys.path.insert(0,os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0,HERE)
import numpy as np, semantic as M
from common import *
res={}
for n in PICK:
    im=load(n); t=time.time(); L=M.recognize(np.asarray(im))
    res[n]=dict(size=im.size,sec=time.time()-t,lines=[dict(box=l['box'],text=l.get('spaced',l['text']),conf=float(l['score'])) for l in L])
    print('ours',n,len(L),flush=True)
json.dump(res,open(OUT+'/ours.json','w'))
