from pathlib import Path
import io, json, tempfile, uuid, zipfile, os, threading
from functools import lru_cache
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from semantic import detect, preprocess, quarter_turns, read_region, recognize, LABELS, ENGINE, REVISION, EN_READER
from feedback import correction_examples, apply_examples
from concurrent.futures import ThreadPoolExecutor
import logging
import time
import urllib.request
import urllib.error

worker=ThreadPoolExecutor(max_workers=1)
export_worker=ThreadPoolExecutor(max_workers=1)
export_jobs={}
feedback_jobs={}


app=FastAPI(docs_url=None,redoc_url=None)
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'batches'
DATA.mkdir(exist_ok=True)
lock=threading.Lock()
def folder(request):
    key=request.headers.get('x-block-workspace') or request.cookies.get('batch','')
    if len(key)!=32 or any(c not in '0123456789abcdef' for c in key): raise HTTPException(403,'Reopen the workspace')
    return DATA/key
def metadata(request,i):
    if len(i)!=32 or not all(c in '0123456789abcdef' for c in i): raise HTTPException(404)
    p=folder(request)/(i+'.json')
    if not p.is_file(): raise HTTPException(404)
    return p
def records(directory,pattern='*.json'):
    # An edited picture keeps X.orig.json beside X.json for Reset; it is a backup, not an image.
    return [p for p in directory.glob(pattern) if '.' not in p.stem]
def save(p,obj):
    with tempfile.NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:
        json.dump(obj,f)
    os.replace(f.name,p)
@app.get('/')
def home(request:Request):
    return FileResponse(ROOT/'index.html',headers={'Cache-Control':'no-store'})
@app.post('/session')
def session(request:Request):
    try:
        key=folder(request).name
    except HTTPException:
        key=uuid.uuid4().hex
    from fastapi.responses import JSONResponse
    return JSONResponse({'key':key},headers={'Cache-Control':'no-store'})
@lru_cache(maxsize=4096)
def cached_metadata(path, mtime, length):
    return json.loads(path.read_text())

def read_metadata(path):
    stat=path.stat()
    return cached_metadata(path,stat.st_mtime_ns,stat.st_size)

def feedback_examples(directory, exclude=None):
    sources=sorted(records(directory),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    return [example for source in sources if source!=exclude
            for example in read_metadata(source).get('feedback',[])]

def learn(image, blocks, directory, exclude=None):
    return apply_examples(blocks,image.size,feedback_examples(directory,exclude),
                          lambda:recognize(np.asarray(image.convert('RGB'))))

def apply_workspace_feedback(directory):
    changed=0
    try:
        examples=feedback_examples(directory)
        for path in records(directory):
            obj=read_metadata(path)
            if obj.get('reviewed') or obj.get('state','ready')!='ready':
                continue
            baseline=obj.get('inferred_blocks',obj['blocks'])
            with Image.open(path.with_suffix('.png')) as image:
                blocks,count=apply_examples(baseline,image.size,examples,
                                            lambda:recognize(np.asarray(image.convert('RGB'))))
            if blocks==obj['blocks'] or (not count and not obj.get('learnedCorrections')):
                continue
            with lock:
                if read_metadata(path)!=obj:
                    continue
                save(path,dict(obj,blocks=blocks,inferred_blocks=baseline,learnedCorrections=count))
                changed+=1
        feedback_jobs[directory]={'state':'ready','changed':changed}
    except Exception:
        logging.exception('Could not apply saved feedback')
        feedback_jobs[directory]={'state':'failed','changed':changed}

@app.post('/apply-feedback')
def queue_feedback(request:Request):
    return start_feedback(folder(request))

def start_feedback(directory):
    with lock:
        if feedback_jobs.get(directory,{}).get('state')!='queued':
            feedback_jobs[directory]={'state':'queued'}
            worker.submit(apply_workspace_feedback,directory)
    return feedback_jobs[directory]

PRIVATE_FIELDS={'feedback','feedback_baseline','inferred_blocks'}

def public_info(obj, summary=False):
    return {k:v for k,v in obj.items() if k not in PRIVATE_FIELDS and (not summary or k!='blocks')}

@app.get('/list')
def listing(request:Request, summary:bool=False):
    directory=folder(request)
    marker=ROOT/'folder-results'/'.workspace'
    paths=sorted(records(directory))
    rows=[read_metadata(p) for p in paths]
    return {
        'folderExport': (ROOT/'folder-results'/'annotated-folder.zip').is_file() and marker.is_file() and marker.read_text().strip()==directory.name,
        'labels':LABELS,
        'feedbackJob':feedback_jobs.get(directory),
        'feedbackCount':sum(len(o.get('feedback',[])) for o in rows),
        'items':[dict(public_info(o,summary), revision=p.stat().st_mtime_ns//1000)
                 for p,o in zip(paths,rows)],
    }

@app.get('/item/{i}')
def item(i:str,request:Request):
    return public_info(read_metadata(metadata(request,i)))

FAST_ENGINE="PaddleOCR PP-OCRv4"+(" + English PP-OCRv5 reader" if EN_READER.exists() else "")+" with section and layout checks "+REVISION

def process(data,name,directory,background=False,mode="vision",batch=None,batch_name=None,options=None):
    try:
        with Image.open(io.BytesIO(data)) as src:
            if src.format not in ('JPEG','PNG','WEBP') or src.width*src.height>24000000: raise ValueError()
            im=ImageOps.exif_transpose(src).convert('RGBA')
            base=Image.new('RGB',im.size,'white')
            base.paste(im,mask=im.getchannel('A'))
            options=dict(options or {})
            # A photograph taken on its side is turned upright first, unless the
            # person chose a turn themselves.
            if options.pop('auto',False) and not options.get('rotate'):
                options['rotate']=quarter_turns(np.asarray(base))
            # Store the flattened label: every box refers to the saved image.
            base=preprocess(base,**options)
    except (ValueError,OSError,Image.DecompressionBombError): raise HTTPException(422,'Use a JPEG, PNG or WebP up to 24 megapixels')
    inferred=[] if background else detect(base,use_vlm=mode=="vision")
    blocks,count=learn(base,inferred,directory) if not background else ([],0)
    i=uuid.uuid4().hex
    directory.mkdir(exist_ok=True)
    info=dict(id=i,name=name[:250],width=base.width,height=base.height,blocks=blocks,engine=ENGINE if mode=="vision" else FAST_ENGINE,mode=mode,state="queued" if background else "ready")
    if options:
        info.update(preprocess=options)
    if batch:
        info.update(batch=batch,batchName=batch_name or "Folder")
    if count: info.update(inferred_blocks=inferred, learnedCorrections=count)
    base.save(directory/(i+'.png'))
    save(directory/(i+'.json'),info)
    if background: worker.submit(regroup,directory/(i+'.json'))
    return public_info(info)

def regroup(p):
    with lock:
        obj=json.loads(p.read_text())
        obj['state']='processing'
        save(p,obj)
    try:
        if os.environ.get('BLOCK_WAIT_FOR_LOCAL_MODEL')=='1':
            deadline=time.monotonic()+1200
            while True:
                try:
                    with urllib.request.urlopen('http://127.0.0.1:3011/health',timeout=2) as response:
                        if response.status==200: break
                except (OSError,urllib.error.URLError):
                    pass
                if time.monotonic()>=deadline: raise RuntimeError('Local Qwen server did not become ready')
                time.sleep(3)
        with Image.open(p.with_suffix('.png')) as im:
            mode=obj.get('mode','vision')
            inferred=detect(im,use_vlm=mode=='vision')
            blocks,count=learn(im,inferred,p.parent,p)
        with lock:
            current=json.loads(p.read_text())
            if current['blocks']!=obj['blocks']:
                raise RuntimeError('Annotations changed during processing')
            current.update(blocks=blocks,state='ready',engine=ENGINE if mode=='vision' else FAST_ENGINE,learnedCorrections=count)
            if count: current['inferred_blocks']=inferred
            else: current.pop('inferred_blocks',None)
            current.pop('error',None)
            save(p,current)
    except Exception as err:
        logging.exception('Annotation job failed')
        with lock:
            current=json.loads(p.read_text())
            current.update(state='failed',error=str(err)[:250])
            save(p,current)

def schedule(p):
    with lock:
        obj=json.loads(p.read_text())
        if obj.get('state') in ('processing','queued'): return
        if obj.get('blocks') and not p.with_suffix('.prior').exists():
            save(p.with_suffix('.prior'),obj)
        obj.update(state='queued')
        save(p,obj)
        worker.submit(regroup,p)

@app.on_event('startup')
def resume_jobs():
    if os.environ.get('BLOCK_BATCH_IMPORT')=='1':
        return
    for p in records(DATA,'*/*.json'):
        obj=json.loads(p.read_text())
        if obj.get('state') in ('queued','processing'):
            worker.submit(regroup,p)

@app.on_event('shutdown')
def pause_jobs():
    worker.shutdown(wait=False,cancel_futures=True)
    export_worker.shutdown(wait=False,cancel_futures=True)

@app.delete('/images')
def remove_images(request:Request,batch:str|None=None):
    # One folder when batch is given, otherwise every image in the workspace.
    if batch is not None and (len(batch)!=32 or any(c not in '0123456789abcdef' for c in batch)):
        raise HTTPException(422,'Invalid folder ID')
    directory=folder(request)
    removed=0
    with lock:
        for p in records(directory):
            if batch is not None and read_metadata(p).get('batch')!=batch: continue
            # the record, its picture, and any edit or prior backups
            for q in directory.glob(p.stem+'.*'): q.unlink(missing_ok=True)
            removed+=1
    return {'removed':removed}
@app.post('/regroup')
def regroup_folder(request:Request):
    for p in records(folder(request)):
        obj=json.loads(p.read_text())
        if not obj.get('reviewed') and (obj.get('engine') not in (ENGINE,FAST_ENGINE) or obj.get('state')=='failed'):
            schedule(p)
    return {'queued':True}

@app.post('/upload')
async def upload(request:Request,name:str,background:bool=True,mode:str='vision',batch:str|None=None,batch_name:str|None=None,flatten:bool=True,rotate:int=0,upscale:int=1,contrast:bool=False,sharpen:bool=False,auto:bool=True):
    if batch is not None and (len(batch)!=32 or any(c not in '0123456789abcdef' for c in batch)):
        raise HTTPException(422,'Invalid folder upload ID')
    batch_name=Path((batch_name or '').replace(chr(92),'/')).name.strip()[:120] or 'Folder'
    if mode not in ('vision','layout'): raise HTTPException(422,'Unknown annotation mode')
    if rotate not in (0,90,180,270) or upscale not in (1,2,3): raise HTTPException(422,'Unknown preprocessing option')
    options=dict(flatten=flatten,rotate=rotate,upscale=upscale,contrast=contrast,sharpen=sharpen,auto=auto)
    data=bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data)>32*1024**2: raise HTTPException(413,'Maximum file size is 32 MB')
    return await run_in_threadpool(process,data,name,folder(request),background,mode,batch,batch_name,options)
@app.get('/image/{i}')
def original(i:str,request:Request):
    # Never cached: an edit rewrites the picture under the same address.
    return FileResponse(metadata(request,i).with_suffix('.png'),headers={'Cache-Control':'no-store'})
def valid_box(box,width,height):
    if not isinstance(box,list) or len(box)!=4 or not all(type(v)==int for v in box): raise HTTPException(422,'A box is four whole numbers')
    x,y,r,d=box
    if not(0<=x<r<=width and 0<=y<d<=height): raise HTTPException(422,'The box must lie inside the image')
    return box

def bounds(poly):
    xs,ys=[p[0] for p in poly],[p[1] for p in poly]
    return [min(xs),min(ys),max(xs),max(ys)]

def valid_poly(poly,width,height):
    """A block outlined by hand: three or more whole-number points inside the image."""
    if not isinstance(poly,list) or not 3<=len(poly)<=200 or not all(isinstance(p,list) and len(p)==2 and all(type(v)==int for v in p) for p in poly):
        raise HTTPException(422,'A shape is three or more points, each two whole numbers')
    x,y,r,d=bounds(poly)
    if not(0<=x<r<=width and 0<=y<d<=height): raise HTTPException(422,'The shape must lie inside the image')
    # ponytail: only a zero area is refused; a self-crossing outline is the person's to fix
    if sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(poly,poly[1:]+poly[:1]))==0: raise HTTPException(422,'The shape has no area')
    return poly

@app.post('/read/{i}')
async def read_box(i:str,request:Request):
    """Read the words inside a box drawn by hand."""
    p=metadata(request,i)
    obj=read_metadata(p)
    body=await request.json()
    if not isinstance(body,dict): raise HTTPException(422)
    poly=body.get('poly')
    if poly is not None: box=bounds(valid_poly(poly,obj['width'],obj['height']))
    else: box=valid_box(body.get('box'),obj['width'],obj['height'])
    def run():
        with Image.open(p.with_suffix('.png')) as im:
            return read_region(im,box,poly)
    return await run_in_threadpool(run)

def carried(blocks,crop,rotate,size,new_size):
    """Boxes moved with the picture: cropped, turned clockwise, then scaled."""
    w,h=size
    out=[]
    for b in blocks:
        x,y,r,d=b['box']
        if crop:
            cx,cy,cr,cd=crop
            x,y,r,d=max(x,cx)-cx,max(y,cy)-cy,min(r,cr)-cx,min(d,cd)-cy
            if r-x<2 or d-y<2: continue
        W,H=(crop[2]-crop[0],crop[3]-crop[1]) if crop else (w,h)
        turn={90:lambda q:[H-q[1],q[0]],180:lambda q:[W-q[0],H-q[1]],270:lambda q:[q[1],W-q[0]]}.get(rotate,lambda q:q)
        pts=None
        if b.get('poly'):
            # ponytail: a shape cut by the crop is flattened onto its edge, not clipped
            pts=[turn([min(max(px,crop[0]),crop[2])-crop[0],min(max(py,crop[1]),crop[3])-crop[1]] if crop else [px,py]) for px,py in b['poly']]
        if rotate==90: x,y,r,d=H-d,x,H-y,r
        elif rotate==180: x,y,r,d=W-r,H-d,W-x,H-y
        elif rotate==270: x,y,r,d=y,W-r,d,W-x
        if rotate in (90,270): W,H=H,W
        kx,ky=new_size[0]/W,new_size[1]/H
        box=[max(0,round(x*kx)),max(0,round(y*ky)),min(new_size[0],round(r*kx)),min(new_size[1],round(d*ky))]
        if box[2]>box[0] and box[3]>box[1]:
            kept=dict(b,box=box)
            kept.pop('poly',None)
            if pts:
                pts=[[min(new_size[0],max(0,round(px*kx))),min(new_size[1],max(0,round(py*ky)))] for px,py in pts]
                if len({tuple(p) for p in pts})>=3:
                    kept.update(poly=pts,box=bounds(pts))
            out.append(kept)
    return out

@app.post('/edit/{i}')
async def edit_image(i:str,request:Request):
    """Crop, turn or clean up a stored label.

    The boxes move with the picture, so a good annotation survives an edit.
    Only when asked -- or when the perspective is flattened, which bends
    every box -- are the blocks found again from scratch. The upload and its
    annotation as they were before the first edit are kept for Reset.
    """
    p=metadata(request,i)
    obj=read_metadata(p)
    body=await request.json()
    if not isinstance(body,dict): raise HTTPException(422)
    reset=body.get('reset') is True
    crop=body.get('crop')
    if crop is not None: valid_box(crop,obj['width'],obj['height'])
    options=dict(flatten=body.get('flatten') is True,rotate=body.get('rotate',0),
                 upscale=body.get('upscale',1),contrast=body.get('contrast') is True,
                 sharpen=body.get('sharpen') is True)
    redo=body.get('reannotate') is True or options['flatten']
    if options['rotate'] not in (0,90,180,270) or options['upscale'] not in (1,2,3):
        raise HTTPException(422,'Unknown preprocessing option')
    if not reset and not redo and crop is None and options==dict(flatten=False,rotate=0,upscale=1,contrast=False,sharpen=False):
        raise HTTPException(422,'Choose an edit first')
    if obj.get('state') in ('queued','processing'): raise HTTPException(409,'This image is still waiting to be annotated')
    png,orig,before=p.with_suffix('.png'),p.with_suffix('.orig.png'),p.with_suffix('.orig.json')
    if reset and not orig.exists(): raise HTTPException(409,'This image has not been edited')
    # Edited before originals were kept with their boxes: find them again.
    redo=redo or (reset and not before.exists())
    def run():
        with Image.open(orig if reset else png) as im:
            image=im.convert('RGB')
        if not reset:
            if crop: image=image.crop(tuple(crop))
            image=preprocess(image,**options)
        if reset and before.exists() and not redo: return image,None,None,0
        if not redo:
            return image,None,carried(obj['blocks'],crop,options['rotate'],(obj['width'],obj['height']),image.size),0
        inferred=detect(image,use_vlm=obj.get('mode','vision')=='vision')
        blocks,count=learn(image,inferred,p.parent,p)
        return image,inferred,blocks,count
    image,inferred,blocks,count=await run_in_threadpool(run)
    with lock:
        current=read_metadata(p)
        if current.get('state') in ('queued','processing'): raise HTTPException(409,'This image is still waiting to be annotated')
        if not orig.exists():
            save(before,current)
            os.replace(png,orig)
        image.save(png)
        if reset:
            orig.unlink()
            if blocks is None:
                # Back exactly as it was; corrections saved since still teach.
                kept=current.get('feedback')
                current=read_metadata(before)
                if kept: current['feedback']=kept
            before.unlink(missing_ok=True)
        if blocks is not None:
            if inferred is not None:
                # New boxes: the baseline they would be corrected from is new too.
                for k in ('feedback_baseline','inferred_blocks','reviewed'): current.pop(k,None)
                if count: current['inferred_blocks']=inferred
                current.update(engine=ENGINE if current.get('mode','vision')=='vision' else FAST_ENGINE,learnedCorrections=count)
            else:
                size=(current['width'],current['height'])
                for k in ('feedback_baseline','inferred_blocks'):
                    if k in current: current[k]=carried(current[k],crop,options['rotate'],size,image.size)
            current['blocks']=blocks
        edits=[] if reset else current.get('edits',[])+[dict(options,crop=crop,reannotated=redo)]
        current.update(width=image.width,height=image.height,state='ready',edits=edits)
        if not edits: current.pop('edits')
        save(p,current)
    return public_info(current)

@app.put('/blocks/{i}')
async def edit(i:str,request:Request):
    p=metadata(request,i)
    obj=json.loads(p.read_text())
    blocks=await request.json()
    if not isinstance(blocks,list) or len(blocks)>5000: raise HTTPException(422)
    for b in blocks:
        if not isinstance(b,dict) or b.get('label') not in LABELS or not isinstance(b.get('text'),str): raise HTTPException(422)
        box=b.get('box')
        if not isinstance(box,list) or len(box)!=4 or not all(type(v)==int for v in box): raise HTTPException(422)
        x,y,r,d=box
        if not(0<=x<r<=obj['width'] and 0<=y<d<=obj['height']): raise HTTPException(422)
        # A shape outlined by hand: its box is always the box around it.
        if b.get('poly') is not None: b['box']=bounds(valid_poly(b['poly'],obj['width'],obj['height']))
        else: b.pop('poly',None)
    with lock:
        obj=json.loads(p.read_text())
        if obj.get('state') in ('queued','processing'): raise HTTPException(409,'Annotation is running')
        baseline=obj.setdefault('feedback_baseline',obj.get('inferred_blocks',obj['blocks']))
        obj['feedback']=correction_examples(baseline,blocks,(obj['width'],obj['height']))
        obj['blocks']=blocks
        obj['reviewed']=True
        save(p,obj)
    # A hand-corrected layout is the training signal; spread it at once.
    if obj['feedback']:
        start_feedback(p.parent)
    return {'saved':True,'feedbackCount':len(obj['feedback']),
            'applying':bool(obj['feedback'])}
def write_annotations(rows, destination):
    # Reserve original names before assigning suffixes to duplicates.
    names={info['name'] for _,info in rows}
    keys=set()
    with destination.open('w',encoding='utf-8') as file:
        file.write('{')
        for _,info in sorted(rows,key=lambda row:(row[1]['name'],row[1]['id'])):
            key=info['name']
            if key in keys:
                duplicate=2
                while f"{key} ({duplicate})" in names or f"{key} ({duplicate})" in keys:
                    duplicate+=1
                key=f"{key} ({duplicate})"
            file.write(',\n' if keys else '\n')
            keys.add(key)
            json.dump(key,file,ensure_ascii=False)
            file.write(': ')
            json.dump([{'box':b['box'],'text':b['text'],**({'poly':b['poly']} if b.get('poly') else {})} for b in info['blocks']],file,ensure_ascii=False)
        file.write('\n}\n')

def export_rows(directory, partial=False,batch=None):
    rows=[(p,read_metadata(p)) for p in records(directory)]
    if batch is not None:
        rows=[row for row in rows if row[1].get('batch')==batch]
    ready=[row for row in rows if row[1].get('state','ready')=='ready']
    if not ready:
        raise HTTPException(404,'No completed images to export')
    if not partial and len(ready)!=len(rows):
        raise HTTPException(409,'Finish or retry annotation before exporting the batch')
    return ready

@app.get('/export')
def export(request:Request):
    return annotation_response(export_rows(folder(request)))

def workspace_keys():
    """Every workspace folder on this server: a 32-character hex name."""
    return sorted(d for d in DATA.iterdir()
                  if d.is_dir() and len(d.name)==32 and all(c in '0123456789abcdef' for c in d.name))

@app.get('/export-all')
def export_everything():
    # One file for every completed image in every workspace on this machine.
    # Workspaces are keyed per browser, so this is the only way to get them all.
    rows=[]
    for directory in workspace_keys():
        try:
            rows.extend(export_rows(directory,partial=True))
        except HTTPException as error:
            if error.status_code!=404: raise
    if not rows:
        raise HTTPException(404,'No completed images to export')
    return annotation_response(rows,'all-annotations.json')

@app.get('/export-zip')
def export_zip(request:Request,batch:str|None=None):
    # A folder with one <image>.json per image, named after the picture (Amazon_1.jpg -> Amazon_1.json).
    rows=export_rows(folder(request),partial=True,batch=batch)
    buffer=io.BytesIO(); used=set()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for _,info in sorted(rows,key=lambda row:(row[1]['name'],row[1]['id'])):
            stem=Path(info['name']).stem; name=stem; n=2
            while name in used: name=f'{stem} ({n})'; n+=1
            used.add(name)
            blocks=[{'box':b['box'],'text':b['text'],**({'poly':b['poly']} if b.get('poly') else {})} for b in info['blocks']]
            archive.writestr(f'annotations/{name}.json',json.dumps({info['name']:blocks},ensure_ascii=False,indent=1))
    return Response(buffer.getvalue(),media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="annotations.zip"','Cache-Control':'private, no-store'})

def annotation_response(rows, filename="product-blocks.json"):
    with tempfile.NamedTemporaryFile(delete=False,suffix='.json') as tmp:
        destination=Path(tmp.name)
    try:
        write_annotations(rows,destination)
        return FileResponse(destination,filename=filename,media_type='application/json',background=BackgroundTask(destination.unlink,missing_ok=True))
    except Exception:
        destination.unlink(missing_ok=True)
        raise

def prepare_export(ticket,rows):
    job=export_jobs[ticket]
    try:
        write_annotations(rows,job['path'])
        job['expires']=time.monotonic()+3600
        job['state']='ready'
    except Exception:
        logging.exception('Could not create annotation JSON')
        job['path'].unlink(missing_ok=True)
        job['state']='failed'
    finally:
        job['expires']=time.monotonic()+3600

@app.post('/export-jobs')
def begin_export(request:Request,batch:str|None=None):
    directory=folder(request)
    with lock:
        for ticket, job in list(export_jobs.items()):
            if job.get('expires',float('inf'))<time.monotonic():
                job['path'].unlink(missing_ok=True)
                del export_jobs[ticket]
        existing=next((ticket for ticket,job in export_jobs.items()
                       if job['workspace']==directory and job['batch']==batch and job['state']=='preparing'),None)
        if existing:
            return {'ticket':existing}
        rows=export_rows(directory,partial=True,batch=batch)
        filename=f"{rows[0][1]['batchName']}-annotations.json" if batch else 'product-blocks.json'
        ticket=uuid.uuid4().hex
        with tempfile.NamedTemporaryFile(delete=False,suffix='.json') as tmp:
            destination=Path(tmp.name)
        export_jobs[ticket]=dict(workspace=directory,batch=batch,filename=filename,path=destination,state='preparing',count=len(rows))
        export_worker.submit(prepare_export,ticket,rows)
        return {'ticket':ticket}

@app.get('/export-jobs/{ticket}')
def export_status(ticket:str,request:Request):
    job=export_jobs.get(ticket)
    if not job or job['workspace']!=folder(request):
        raise HTTPException(404)
    return {k:job[k] for k in ('state','count')}

@app.get('/download/{ticket}')
def download_export(ticket:str):
    job=export_jobs.get(ticket)
    if not job or job['state']!='ready' or job['expires']<time.monotonic():
        raise HTTPException(404)
    return FileResponse(job['path'],filename=job['filename'],media_type='application/json',headers={'Cache-Control':'private, no-store'})

@lru_cache(maxsize=1)
def reviewed_folder_ids(archive, revision):
    with zipfile.ZipFile(archive) as source:
        return {json.loads(source.read(name))['id'] for name in source.namelist()
                if name.endswith('/blocks.json')}

@app.get('/folder-export')
def export_reviewed_folder(request:Request):
    directory=folder(request)
    archive=ROOT/'folder-results'/'annotated-folder.zip'
    marker=ROOT/'folder-results'/'.workspace'
    if not marker.is_file() or marker.read_text().strip()!=directory.name or not archive.is_file():
        raise HTTPException(404,'The folder export is unavailable')
    ids=reviewed_folder_ids(archive,archive.stat().st_mtime_ns)
    rows=[row for row in export_rows(directory,partial=True) if row[1]['id'] in ids]
    if not rows:
        raise HTTPException(404,'No completed images to export')
    return annotation_response(rows,'annotated-folder.json')

@app.get('/source')
def source():
    files = (
        'README.md', 'requirements.txt', 'app.py', 'index.html', 'detector.py',
        'feedback.py', 'ingredients.py', 'layout.py', 'sections.py', 'semantic.py',
        'evaluate.py', 'test_deskew.py', 'test_headings.py','test_columns.py','test_product_name.py', 'test_feedback.py', 'test_sections.py', 'test_faint.py', 'test_preprocess.py','test_spacing.py', '.gitignore',
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            path = ROOT/name
            if path.is_file():
                archive.write(path,name)
    return Response(buffer.getvalue(), media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="product-block-pipeline.zip"'})
