"""Side-by-side: Block Studio's finished blocks against the rivals' raw lines."""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from PIL import Image,ImageDraw,ImageFont
from score import tab,E as RAW
from common import load
full=json.load(open(HERE+'/full.json')); fs=json.load(open(HERE+'/full_scores.json'))
stock=json.load(open(HERE+'/stock.json')); ss=json.load(open(HERE+'/stock_scores.json'))
F=lambda s:ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',s)
H=820
def ours(n):
    im=Image.open(f'{HERE}/full/{n[:-4]}.png').convert('RGB'); d=ImageDraw.Draw(im,'RGBA')
    w=max(3,im.width//300); f=F(max(13,round(im.height/H*15)))
    for i,b in enumerate(full[n]['blocks'],1):
        x,y,r,dn=b['box']
        d.rectangle(b['box'],outline=(20,110,200,255),width=w)
        lab=f"{i} {b['label']}"; tw=d.textlength(lab,font=f); th=f.size+5
        # The chip sits above the block where there is room, else just inside it,
        # so a label never hides the print it names.
        ty=y-th if y-th>=0 else y
        d.rectangle([x,ty,x+tw+7,ty+th],fill=(20,110,200,235))
        d.text((x+4,ty+2),lab,fill='white',font=f)
    return im,f"{fs[n]['words']} valid words, {fs[n]['junk']} junk, {len(full[n]['blocks'])} blocks"
def rival(e,n):
    im=load(n); d=ImageDraw.Draw(im,'RGBA'); w=max(3,im.width//300)
    src=stock[n]['lines'] if e=='Stock RapidOCR' else RAW[e][n]['lines']
    for l in src:
        c=(20,160,80,255) if l['conf']>=.85 else (230,150,0,255) if l['conf']>=.6 else (210,40,40,255)
        d.rectangle(l['box'],outline=c,width=w)
    t=ss[n] if e=='Stock RapidOCR' else tab[e][n]
    return im,f"{t['words']} valid words, {t['junk']} junk, {t['lines']} lines"
def panel(title,im,sub,bad):
    s=H/im.height; im=im.resize((round(im.width*s),H))
    bar=Image.new('RGB',(max(im.width,430),78),'white'); b=ImageDraw.Draw(bar)
    b.text((8,4),title,fill='black',font=F(27)); b.text((8,40),sub,fill=(170,30,30) if bad else (55,55,55),font=F(24))
    out=Image.new('RGB',(max(im.width,430),H+78),'white'); out.paste(bar,(0,0)); out.paste(im,(0,78)); return out
def sheet(n,path,cap=2600,rivals=('EasyOCR','Tesseract (auto)')):
    """One example: our blocks beside each rival, saved as its own figure."""
    ps=[panel('Block Studio (full pipeline)',*ours(n),False)]
    for e in rivals:
        i2,s2=rival(e,n); t=ss[n] if e=='Stock RapidOCR' else tab[e][n]
        ps.append(panel(e,i2,s2,t['junk']>t['words']*.3 or t['words']<10))
    w=sum(p.width for p in ps)+24*(len(ps)-1)
    r=Image.new('RGB',(w,ps[0].height+52),'white'); ImageDraw.Draw(r).text((8,10),n,fill='black',font=F(28))
    x=0
    for p in ps: r.paste(p,(x,52)); x+=p.width+24
    if r.width>cap: r=r.resize((cap,round(r.height*cap/r.width)))
    r.save(path); print(path,r.size)

if __name__=='__main__':
    for n in ('Ebay_291.jpg','Ebid_160.jpg','Amazon_299.jpg','Amazon_190.jpg','Ebay_134.jpg'):
        sheet(n,f"{HERE}/../cmp_{n[:-4].lower()}.jpg")
    for n in ('Ebay_134.jpg','Amazon_124.jpg'):
        sheet(n,f"{HERE}/../cmp_stock_{n[:-4].lower()}.jpg",rivals=('Stock RapidOCR',))
