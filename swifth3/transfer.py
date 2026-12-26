"""Background retrieval of GHCR layers, pinned by the worker image."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import urllib.request as url

HERE=Path(__file__).resolve().parent
CACHE=Path('/opt/projectswift-h3/cache')
PACK=CACHE/'transformer-3'
REPO='agsdaegrytewwerty/projectswift-comfyui'
MODELS=json.loads((HERE/'assets.json').read_bytes())['models']
NAME=MODELS[0]['file']
READY=threading.Event()
ENABLED=threading.Event()


def require(value,reason):
    if not value:
        raise ValueError('H3 '+reason)


def get(kind,digest):
    require(re.fullmatch(r'sha256:[0-9a-f]{64}',digest),'artifact digest')
    with url.urlopen(f'https://ghcr.io/token?service=ghcr.io&scope=repository:{REPO}:pull',timeout=20) as res:
        token=json.load(res)['token']
    req=url.Request(f'https://ghcr.io/v2/{REPO}/{kind}/{digest}',headers={
        'Accept':'application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json'})
    req.add_unredirected_header('Authorization','Bearer '+token)
    return url.urlopen(req,timeout=90)


def small(kind,digest):
    with get(kind,digest) as res:
        raw=res.read(8<<20)
    require('sha256:'+hashlib.sha256(raw).hexdigest()==digest,'metadata checksum')
    return json.loads(raw)


def pull(job):
    from . import weights
    require(job.models==MODELS,'unexpected worker assets')
    key=(HERE/'digest').read_text().strip()
    mark=CACHE/'ready.json'
    target=job.root/'vae'
    if mark.exists():
        try:
            state=json.loads(mark.read_bytes())
            if state['digest']==key and state['files']==files(PACK,target):
                job.received=job.total
                job.done=3
                READY.set()
                return
        except (KeyError,ValueError,OSError):
            pass
    layers=small('manifests',key)['layers']
    chunks={l['annotations']['org.opencontainers.image.title']:l for l in layers}
    config=small('blobs',chunks.pop('layout.json')['digest'])
    parts=config['parts']
    sizes=config['sizes']
    vaes={Path(m['file']).name:m for m in MODELS[1:]}
    allowed=set(vaes) | {'index.json','index.sha256','source.header','rest.safetensors'} | {f'{i:03}.bin' for i in range(200)}
    require(config['version']==1 and config['hashes']==[m['sha256'] for m in MODELS],'artifact revision')
    require(set(sizes)==allowed and set(parts)==set(chunks),'artifact file set')
    offsets=dict.fromkeys(allowed,0)
    for name,entries in parts.items():
        require(re.fullmatch(r'part-\d{3}\.dat',name),'layer name')
        count=0
        for f,rec in entries:
            start,n,mode,r,c,_,length,side=rec
            require(f in offsets and start==offsets[f] and 0<n<=8<<20 and mode in (1,2,4)
                    and 0<length<=10<<20 and not (r or c or side),'layer offsets')
            offsets[f]+=n
            count+=length
        require(0<count<=1200_000_000 and count==chunks[name]['size'],'layer length')
    require(offsets==sizes and sum(sizes.values())<46_000_000_000,'artifact sizes')
    CACHE.mkdir(exist_ok=True,parents=True)
    target.mkdir(exist_ok=True,parents=True)
    work=CACHE/'incoming'
    work.mkdir(exist_ok=True)
    job.total=sum(l['size'] for l in chunks.values())
    job.received=0
    lock=threading.Lock()
    before=time.monotonic()
    job.update('downloading','Receiving verified H3 BF16 weights and VAEs')
    def progress(delta):
        with lock:
            job.received+=delta
            job.update('downloading','Receiving verified H3 BF16 weights and VAEs',
                       int(job.received/max(1,time.monotonic()-before)))

    def layer(name):
        info=chunks[name]
        part=work/(name+'.done')
        if part.exists() and part.read_text()==info['digest']:
            ok=True
            for f,rec in parts[name]:
                path=work/f
                if not path.is_file():
                    ok=False
                    break
                with path.open('rb') as src:
                    src.seek(rec[0])
                    if hashlib.sha256(src.read(rec[1])).hexdigest()!=rec[5]:
                        ok=False
                        break
            if ok:
                progress(info['size'])
                return
        for attempt in range(4):
            n=0
            try:
                digest=hashlib.sha256()
                with get('blobs',info['digest']) as res:
                    for f,rec in parts[name]:
                        data=res.read(rec[6])
                        digest.update(data)
                        raw=weights.decode(rec,data,b'')
                        fd=os.open(work/f,os.O_CREAT|os.O_WRONLY,0o644)
                        try:
                            require(os.pwrite(fd,raw,rec[0])==rec[1],'short write')
                        finally:
                            os.close(fd)
                        n+=len(data)
                        progress(len(data))
                require('sha256:'+digest.hexdigest()==info['digest'],'layer checksum')
                part.write_text(info['digest'])
                return
            except Exception:
                progress(-n)
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(layer,parts))
    job.update('downloading','Checking H3 package')
    for name,size in sizes.items():
        require((work/name).stat().st_size==size,'file length')
    for name,m in vaes.items():
        with (work/name).open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==m['sha256'],'VAE hash')
    idx=json.loads((work/'index.json').read_bytes())
    require(idx['original_sha256']==MODELS[0]['sha256'] and len(idx['tensors'])==200 and idx['bits']==3,'pack index')
    PACK.mkdir(exist_ok=True)
    for name in allowed:
        os.replace(work/name,(target if name in vaes else PACK)/name)
    mark.write_text(json.dumps(dict(digest=key,files=files(PACK,target))))
    job.done=3
    READY.set()


def files(pack,vae):
    names=[pack/f'{i:03}.bin' for i in range(200)]
    names.extend(pack/n for n in ['index.json','index.sha256','source.header','rest.safetensors'])
    names.extend(vae/Path(m['file']).name for m in MODELS[1:])
    return [[p.stat().st_size,p.stat().st_mtime_ns] for p in names]


def prefetch(job):
    if not ENABLED.is_set() or os.environ.get('PROJECTSWIFT_H3_FAST','1')=='0' or (job.root/'diffusion_models'/NAME).is_file():
        return False
    old=sum(m['bytes'] for m in job.models)
    try:
        pull(job)
        print('H3 compressed weights and VAEs ready',flush=True)
        return True
    except Exception as e:
        print('H3 package unavailable, using upstream weights:',type(e).__name__,flush=True)
        READY.clear()
        job.total,job.received,job.done=old,0,0
        # Release only the incomplete staging directory owned by this downloader.
        if (CACHE/'incoming').is_dir():
            shutil.rmtree(CACHE/'incoming',ignore_errors=True)
        return False
