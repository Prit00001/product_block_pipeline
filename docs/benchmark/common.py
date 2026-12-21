import os
HERE=os.path.dirname(os.path.abspath(__file__))
import os,json,glob
from PIL import Image,ImageOps
SRC=os.path.expanduser('~/Downloads/03'); OUT=HERE
names=sorted(os.listdir(SRC)); names=[n for n in names if n.lower().endswith(('.jpg','.jpeg','.png','.webp'))]
PICK=names[::23][:40]
def load(n,cap=1600):
    im=ImageOps.exif_transpose(Image.open(os.path.join(SRC,n))).convert('RGB')
    s=cap/max(im.size)
    return im.resize((round(im.width*s),round(im.height*s))) if s<1 else im
