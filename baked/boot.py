"""Offline H3 restore into the exact shared worker packet and VAE layout."""
from pathlib import Path
import concurrent.futures as cf
import ctypes as ct
import hashlib
import http.server
import json
import os
import socket
import sys
import threading
import time

ROOT=Path('/opt/ComfyUI')
HERE=Path(__file__).resolve().parent
ASSETS=HERE/'assets'
CACHE=Path('/opt/projectswift-h3/cache')
MODELS=ROOT/'models'
PACK=CACHE/'transformer-3'
STATUS={'ready':False,'label':'launch','detail':'Checking H3 assets','eta_text':''}
def check(ok,message):
    if not ok: raise RuntimeError(message)
def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def restore(assets,pack,models,threads=6):
    sys.path.insert(0,str(HERE))
    import weights
    lib=ct.CDLL(str(HERE/'codec.so'))
    lib.unpack.argtypes=[ct.c_void_p,ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_uint]
    start=time.monotonic()
    layout=json.loads((assets/'layout.json').read_bytes())
    sizes=layout['sizes']
    hashes=layout['sha256']
    specs=json.loads((HERE/'models.json').read_bytes())['models']
    vaes={Path(m['file']).name:m['sha256'] for m in specs[1:]}
    check(set(sizes)==set(hashes)==(set(vaes)|{'index.json','index.sha256','source.header','rest.safetensors'}|{f'{i:03d}.bin' for i in range(200)}),'Unexpected asset list')
    for name,digest in vaes.items():check(hashes[name]==digest,'VAE pin')
    pack.mkdir(parents=True,exist_ok=True)
    (models/'vae').mkdir(parents=True,exist_ok=True)
    def path(name):
        return (models/'vae' if name in vaes else pack)/name
    done=pack.parent/'baked-v1.json'
    def signature():
        return [sha(assets/'layout.json'),{n:[path(n).stat().st_size,path(n).stat().st_mtime_ns] for n in sizes}]
    try:
        if json.loads(done.read_bytes())==signature():return
    except (OSError,ValueError):pass
    done.unlink(missing_ok=True)
    groups={n:[] for n in sizes}
    for i,entries in enumerate(layout['parts']):
        src=assets/f'part-{i:03d}.dat'
        end=0
        for offset,length,name,*rec in entries:
            check(offset==end and 0<length<360000000,'Asset range')
            groups[name].append((src,offset,length,rec))
            end+=length
        check(end==src.stat().st_size,'Truncated part')
    def one(name):
        dest=path(name)
        tmp=dest.with_suffix(dest.suffix+'.partial')
        h=hashlib.sha256()
        with tmp.open('wb') as out:
            for src,offset,length,rec in groups[name]:
                with src.open('rb') as f:
                    f.seek(offset)
                    data=f.read(length)
                check(len(data)==length,'Short part')
                if name.endswith('.bin'):
                    n,size,digest=rec
                    check(0<n<=160000000 and size==sizes[name] and size<=3*n and hashes[name]==digest,'Projection geometry')
                    raw=ct.create_string_buffer(size)
                    check(lib.unpack(data,length,n,raw,size)==0,'H3 transport decode')
                else:
                    check(rec[0][0]==out.tell(),'Sidecar offset')
                    raw=weights.decode(rec[0],data,b'')
                h.update(raw)
                out.write(raw)
                del raw,data
            check(out.tell()==sizes[name] and h.hexdigest()==hashes[name],'H3 file verification '+name)
        tmp.replace(dest)
    names=sorted(sizes,key=sizes.get,reverse=True)
    with cf.ThreadPoolExecutor(threads) as pool:
        futures=[pool.submit(one,n) for n in names]
        for i,f in enumerate(cf.as_completed(futures),1):
            f.result()
            STATUS['detail']=f'Restoring H3 · {i} of {len(names)} files verified'
            if i%30==0:print(STATUS['detail'],flush=True)
    idx=json.loads((pack/'index.json').read_bytes())
    check(idx['original_sha256']==specs[0]['sha256'] and len(idx['tensors'])==200 and idx['bits']==3,'Transformer pin')
    for i,t in enumerate(idx['tensors']):check(hashes[f'{i:03}.bin']==t['sha256'],'Projection hash')
    check(hashes['rest.safetensors']==idx['rest_sha256'] and hashes['source.header']==idx['header_sha256'],'Model hashes')
    done.write_text(json.dumps(signature()))
    print('Restored and checked offline H3 assets',sum(sizes.values()),round(time.monotonic()-start,2),flush=True)

class Server(http.server.ThreadingHTTPServer):
    address_family=socket.AF_INET6
    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6,socket.IPV6_V6ONLY,0)
        super().server_bind()
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0]!='/startup_status':
            self.send_error(503)
            return
        b=json.dumps(STATUS).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def log_message(self,*a):pass

if __name__=='__main__':
    port=os.environ.get('PORT','8188')
    with Server(('::',int(port)),Handler) as srv:
        threading.Thread(target=srv.serve_forever,daemon=True).start()
        restore(ASSETS,PACK,MODELS)
        os.chdir(ROOT)
        sys.path.insert(0,str(ROOT))
        from swifth3.worker import supported
        check(supported(),'H3 requires a supported CUDA device')
        srv.shutdown()
    os.execv(sys.executable,[sys.executable,'main.py','--listen','0.0.0.0,::','--port',port,'--disable-pinned-memory','--reserve-vram','1.0','--disable-auto-launch','--disable-api-nodes'])
