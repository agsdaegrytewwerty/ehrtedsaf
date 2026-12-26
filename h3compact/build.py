"""Stream pinned upstream weights into the H3Speed v2 disk format."""
from pathlib import Path
import ctypes as ct
import hashlib
import json
import math
import http.client
import struct
import sys
import time
import urllib.request as url

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'compact'))
import weights as w
from weights import require

shapes={'attn.qkv_proj':[21504,5376],'attn.out_proj':[5376,7168],
        'mlp.fc1':[28672,5376],'mlp.fc2':[5376,14336]}
spec={f'blocks.{i}.{name}.weight':shape for i in range(50) for name,shape in shapes.items()}
lib=ct.CDLL(str(HERE/'packet.so'))
lib.make_packet.argtypes=[w.ptr,w.integer,w.ptr,ct.POINTER(w.integer)]
lib.check_packet.argtypes=[w.ptr,w.integer,w.ptr,w.integer,w.integer]


def packet(src):
    n=len(src)//2
    require(n>0 and n%256==0 and len(src)==n*2,'matrix')
    pos=n+3*(n//8)+4*(n//256+1)
    dest=ct.create_string_buffer(pos+n)
    base=w.integer()
    used=lib.make_packet(src,n,dest,ct.byref(base))
    require(used>=0 and pos+used<len(src),'packet length')
    require(lib.check_packet(src,n,dest,base,used)==1,'lossless packet')
    return memoryview(dest).cast('B')[:pos+used],base.value,used


class Reader:
    def __init__(self,model):
        self.model=model
        self.url=f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{model['file']}?download=true"
        self.response=None
        self.pos=0
        self.sha=hashlib.sha256()

    def read(self,n):
        require(0<=n<=400_000_000 and self.pos+n<=self.model['bytes'],'range')
        chunks=[]
        failed=0
        while n:
            try:
                if self.response is None:
                    request=url.Request(self.url,headers={'Range':f'bytes={self.pos}-','User-Agent':'Swift-H3-release'})
                    self.response=url.urlopen(request,timeout=180)
                    if self.response.status==206:
                        require(self.response.headers['Content-Range'].startswith(f'bytes {self.pos}-'),'offset')
                    else:
                        require(self.pos==0 and self.response.status==200,'range support')
                b=self.response.read(min(n,8<<20))
                if not b:
                    raise EOFError
                chunks.append(b)
                self.sha.update(b)
                n-=len(b)
                self.pos+=len(b)
            except (OSError, EOFError, http.client.HTTPException):
                if self.response:
                    self.response.close()
                    self.response=None
                failed+=1
                if failed>=6:
                    raise
                time.sleep(2**failed)
        return b''.join(chunks)

    def finish(self):
        self.response.close()
        require(self.pos==self.model['bytes'] and self.sha.hexdigest()==self.model['sha256'],'source checksum')


class Store:
    def __init__(self,dest):
        self.path=dest
        dest.mkdir()
        self.parts={}
        self.file=None
        self.sizes={}
        self.total=0

    def write(self,name,buf,step=1):
        for at in range(0,len(buf),w.CHUNK):
            block=bytes(buf[at:at+w.CHUNK])
            if not self.file or self.file.tell()>=1100_000_000:
                if self.file:
                    self.file.close()
                self.key=f'part-{len(self.parts):03}.dat'
                self.file=(self.path/self.key).open('wb')
                self.parts[self.key]=[]
            mode=1
            data=w.compress(block,1 if step==1 else 3)
            if step!=1:
                tmp=ct.create_string_buffer(len(block))
                require(w.lib.planes(block,tmp,len(block),step,0)==0,'byte layout')
                alt=w.compress(tmp,3)
                if len(alt)<len(data):
                    data,mode=alt,step
            sha=hashlib.sha256(block).hexdigest()
            offset=self.sizes.get(name,0)
            rec=[offset,len(block),mode,0,0,sha,len(data),0]
            w.decode(rec,bytes(data),b'')
            self.parts[self.key].append([name,rec])
            self.sizes[name]=offset+len(block)
            self.file.write(data)
            self.total+=len(data)

    def finish(self,assets):
        self.file.close()
        layout=dict(version=1,sizes=self.sizes,parts=self.parts,
                    hashes=[m['sha256'] for m in assets])
        (self.path/'layout.json').write_text(json.dumps(layout,separators=(',',':')))
        print('Verified H3 download bytes',self.total,'restored bytes',sum(self.sizes.values()),flush=True)


def header(reader):
    first=reader.read(8)
    length,=struct.unpack('<Q',first)
    require(0<length<16<<20,'safetensors header')
    raw=reader.read(length)
    return first+raw,json.loads(raw)


def transformer(reader,store):
    source,fields=header(reader)
    store.write('source.header',source)
    metadata=fields.pop('__metadata__',None)
    ordered=sorted(fields,key=lambda k:fields[k]['data_offsets'][0])
    side={} if metadata is None else {'__metadata__':metadata}
    pos=0
    for name in ordered:
        if name not in spec:
            a,b=fields[name]['data_offsets']
            side[name]=dict(fields[name],data_offsets=[pos,pos+b-a])
            pos+=b-a
    prefix=json.dumps(side,separators=(',',':')).encode()
    prefix+=b' '*(-len(prefix)%8)
    prefix=struct.pack('<Q',len(prefix))+prefix
    rest=hashlib.sha256(prefix)
    store.write('rest.safetensors',prefix)
    tensors={}
    original=packed=0
    ids={name:i for i,name in enumerate(spec)}
    for n,name in enumerate(ordered):
        e=fields[name]
        a,b=e['data_offsets']
        require(a+len(source)==reader.pos and e['dtype']=='BF16' and b-a==math.prod(e['shape'])*2,'tensor')
        block=reader.read(b-a)
        if name in spec:
            require(e['shape']==spec[name],'BF16 shape')
            data,base,spills=packet(block)
            tensors[name]=dict(name=name,shape=e['shape'],base=base,spills=spills,
                               sha256=hashlib.sha256(data).hexdigest())
            original+=len(block)
            packed+=len(data)
            store.write(f'{ids[name]:03}.bin',data)
            del data
        else:
            rest.update(block)
            store.write('rest.safetensors',block,2)
        del block
        if (n+1)%50==0:
            print('Verified',n+1,'tensors,',reader.pos,'source bytes',flush=True)
    reader.finish()
    require(len(tensors)==200,'projection count')
    index=dict(format=2,bits=3,original_sha256=reader.sha.hexdigest(),original_bytes=reader.pos,
               header_sha256=hashlib.sha256(source).hexdigest(),rest_sha256=rest.hexdigest(),
               tensors=[tensors[name] for name in spec],packed=packed,original=original)
    raw=json.dumps(index,indent=2).encode()
    store.write('index.json',raw)
    store.write('index.sha256',(hashlib.sha256(raw).hexdigest()+'\n').encode())
    print('Verified 200 packed BF16 projections',packed,flush=True)


def vae(reader,store):
    name=Path(reader.model['file']).name
    head,fields=header(reader)
    store.write(name,head)
    fields.pop('__metadata__',None)
    for e in sorted(fields.values(),key=lambda e:e['data_offsets'][0]):
        a,b=e['data_offsets']
        require(a+len(head)==reader.pos,'VAE layout')
        step={'F32':4,'F16':2,'BF16':2}[e['dtype']]
        for p in range(a,b,w.CHUNK):
            store.write(name,reader.read(min(b-p,w.CHUNK)),step)
    reader.finish()
    print('Verified',name,flush=True)


if __name__=='__main__':
    assets=json.loads((HERE/'assets.json').read_bytes())['models']
    store=Store(Path(sys.argv[1]))
    transformer(Reader(assets[0]),store)
    for model in assets[1:]:
        vae(Reader(model),store)
    store.finish(assets)
