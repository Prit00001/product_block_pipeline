import os
HERE=os.path.dirname(os.path.abspath(__file__))
import sys,json,time; sys.path.insert(0,HERE)
import numpy as np, easyocr
from common import *
r=easyocr.Reader(['en'],gpu=False,verbose=False); res={}
for n in PICK:
    im=load(n); t=time.time(); out=r.readtext(np.asarray(im))
    res[n]=dict(size=im.size,sec=time.time()-t,lines=[dict(box=[int(min(p[0] for p in b)),int(min(p[1] for p in b)),int(max(p[0] for p in b)),int(max(p[1] for p in b))],text=t_,conf=float(c)) for b,t_,c in out])
    print('easy',n,len(out),flush=True)
json.dump(res,open(OUT+'/easy.json','w'))
