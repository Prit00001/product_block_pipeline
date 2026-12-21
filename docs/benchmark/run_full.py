"""Our side of the comparison: the whole Block Studio pipeline, as an upload goes through it
(auto-rotate, flatten/unbend, panel split, layout regions, grouping into blocks)."""
import os,sys,json,time,logging
HERE=os.path.dirname(os.path.abspath(__file__)); logging.disable(logging.INFO)
sys.path.insert(0,os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0,HERE)
import numpy as np
from PIL import Image,ImageOps
import semantic as M
from common import PICK,SRC
os.makedirs(HERE+'/full',exist_ok=True); res={}
for n in PICK:
    t=time.time()
    base=ImageOps.exif_transpose(Image.open(os.path.join(SRC,n))).convert('RGB')
    r=M.quarter_turns(np.asarray(base))
    base=M.preprocess(base,flatten=True,rotate=r,upscale=1,contrast=False,sharpen=False)
    blocks=M.detect(base,use_vlm=False)
    base.save(f'{HERE}/full/{n[:-4]}.png')
    res[n]=dict(size=base.size,sec=time.time()-t,blocks=[dict(box=b['box'],label=b['label'],text=b['text'],conf=b.get('textScore') or b.get('confidence') or 0) for b in blocks])
    print('full',n,len(blocks),round(time.time()-t,1),flush=True)
json.dump(res,open(HERE+'/full.json','w'))
