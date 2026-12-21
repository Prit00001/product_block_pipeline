import os
HERE=os.path.dirname(os.path.abspath(__file__))
import json,re,os,statistics as st
OUT=HERE
W={w.strip().lower() for w in open('/usr/share/dict/words')}
def valid(t):
    t=t.lower()
    return t in W or (t.endswith('s') and t[:-1] in W) or (t.endswith('es') and t[:-2] in W) or (t.endswith('ed') and t[:-2] in W) or (t.endswith('ing') and t[:-3] in W)
def toks(lines): return [t for l in lines for t in re.findall(r"[A-Za-z]{3,}",l['text'])]
E={k:json.load(open(f'{OUT}/{f}.json')) for k,f in (('Ours','ours'),('EasyOCR','easy'),('Tesseract (auto)','tess3'),('Tesseract (sparse)','tess11'))}
names=list(E['Ours'])
def per(e,n):
    L=E[e][n]['lines']; T=toks(L); v=sum(valid(t) for t in T)
    return dict(words=v,junk=len(T)-v,lines=len(L),sec=E[e][n]['sec'])
tab={e:{n:per(e,n) for n in names} for e in E}
if __name__=='__main__':
    print(f"{'engine':20}{'valid words':>12}{'junk tokens':>12}{'junk %':>8}{'images <50% of best':>20}{'sec/img':>9}")
    best={n:max(tab[e][n]['words'] for e in E) for n in names}
    for e in E:
        w=sum(tab[e][n]['words'] for n in names); j=sum(tab[e][n]['junk'] for n in names)
        weak=sum(tab[e][n]['words']<.5*best[n] for n in names)
        print(f"{e:20}{w:12}{j:12}{100*j/max(1,w+j):8.1f}{weak:20}{st.mean(tab[e][n]['sec'] for n in names):9.1f}")
