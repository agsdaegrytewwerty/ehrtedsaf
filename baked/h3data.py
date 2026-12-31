"""Read all existing H3 pack layers and measure exact transport payload bytes."""
from oci import *
store=Parts("opt/swift-h3/assets")
import concurrent.futures as cf, ctypes as ct, sys, os, time
sys.path.insert(0,'compact')
import weights
dll=ct.CDLL('./codec.so')
dll.encode_checked.argtypes=[ct.c_void_p,ct.c_uint,ct.c_uint,ct.c_void_p,ct.c_uint]
parts={m['annotations']['org.opencontainers.image.title']:m for m in fetch(pack,'manifests')['layers']}
config=fetch(parts.pop('layout.json')['digest'])
assets=json.loads(Path('h3compact/assets.json').read_bytes())['models']
assert config['hashes']==[m['sha256'] for m in assets]
assert len(parts)==30 and sum(p['size'] for p in parts.values())==32691530477
sizes=config['sizes']
seen={f:0 for f in sizes}
hashes={f:hashlib.sha256() for f in sizes}
side=old=0
projection=bytearray()
def verify(name,raw):
    n=(21504*5376,5376*7168,28672*5376,5376*14336)[int(name[:3])%4]
    buf=ct.create_string_buffer(len(raw))
    length=dll.encode_checked(ct.byref(ct.c_ubyte.from_buffer(raw)),n,len(raw),buf,len(raw))
    assert length>0,(name,length)
    return name,n,len(raw),memoryview(buf).cast('B')[:length]
totals=[0,0,0]
def consume():
    name,n,size,data=jobs.pop(0).result()
    store.append([name,n,size,hashes[name].hexdigest()],data)
    totals[0]+=1
    totals[1]+=len(data)
    totals[2]+=n
begin=time.monotonic()
jobs=[]
names=sorted(parts)
index=b''
with cf.ThreadPoolExecutor(3) as io,cf.ThreadPoolExecutor(2) as cpu:
    def submit(i):
        k=names[i]
        return io.submit(fetch,parts[k]['digest'],'blobs',Path(os.environ['RUNNER_TEMP'])/k)
    todo=[submit(i) for i in range(3)]
    for i,name in enumerate(names):
        path=todo[i].result()
        if i+3<len(names):todo.append(submit(i+3))
        with path.open('rb') as file:
            for f,rec in config['parts'][name]:
                assert seen[f]==rec[0]
                enc=file.read(rec[6])
                raw=weights.decode(rec,enc,b'')
                hashes[f].update(raw)
                seen[f]+=len(raw)
                if f.endswith('.bin'):
                    old+=len(enc)
                    assert len(projection)==rec[0]
                    projection.extend(raw)
                    if seen[f]==sizes[f]:
                        if len(jobs)>=2: consume()
                        jobs.append(cpu.submit(verify,f,projection))
                        projection=bytearray()
                else:
                    side+=len(enc)
                    store.append([f,rec],enc)
                    if f=='index.json': index+=bytes(raw)
            assert file.tell()==parts[name]['size']
        path.unlink()
        print('Verified layer',name,totals[0],round(time.monotonic()-begin,2),flush=True)
while jobs:consume()
assert seen==sizes and totals[0]==200
info=json.loads(index)
assert info['original_sha256']==assets[0]['sha256']
for i,tensor in enumerate(info['tensors']):
    assert hashes[f'{i:03}.bin'].hexdigest()==tensor['sha256']
for a in assets[1:]:
    assert hashes[Path(a['file']).name].hexdigest()==a['sha256']
assert hashes['rest.safetensors'].hexdigest()==info['rest_sha256']
assert hashes['source.header'].hexdigest()==info['header_sha256']
assert totals[2]==19267584000 and totals[1]+side==31606539015
print('VERIFIED',totals,side,flush=True)
store.finish(dict(sizes=sizes,sha256={k:h.hexdigest() for k,h in hashes.items()},source=pack),'h3-data-v1')
