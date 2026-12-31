"""Build and restore independently verifiable lossless safetensors blocks."""
import concurrent.futures as cf
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import time

HERE = Path(__file__).resolve().parent
lib = ct.CDLL(str(HERE/'layout.so'))
z = ct.CDLL(os.getenv('ZSTD_LIBRARY', 'libzstd.so.1'))
ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
lib.planes.argtypes = [ptr, ptr, size, integer, integer]
lib.sort8.argtypes = lib.restore8.argtypes = [ptr, ptr, ptr, integer, integer]
z.ZSTD_compressBound.argtypes = [size]
z.ZSTD_compressBound.restype = size
z.ZSTD_compress.argtypes = [ptr, size, ptr, size, integer]
z.ZSTD_decompress.argtypes = [ptr, size, ptr, size]
z.ZSTD_isError.argtypes = [size]
z.ZSTD_decompress.restype = z.ZSTD_compress.restype = size
LIMIT = 128 << 20
CHUNK = 8 << 20


def require(ok, label):
    if not ok:
        raise ValueError('Invalid ' + label)


def blocks(path):
    with path.open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        require(0 < n < 16 << 20, 'header size')
        header = json.loads(f.read(n))
    header.pop('__metadata__', None)
    yield 0, n+8, 1, 0, 0
    pos = 0
    for entry in sorted(header.values(), key=lambda e: e['data_offsets'][0]):
        a,b = entry['data_offsets']
        require(a == pos and b >= a, 'tensor range')
        pos = b
        step = {'F32':4, 'F16':2, 'BF16':2}.get(entry['dtype'],1)
        if entry['dtype']=='F8_E4M3' and len(entry['shape'])==2:
            r,c = entry['shape']
            if r*c == b-a and 0 < r <= 32768 and 0 < c <= 32768 and not (r%8 or c%8) and b-a <= LIMIT:
                yield 8+n+a, b-a, 8, r, c
                continue
        for off in range(a,b,CHUNK):
            yield 8+n+off, min(CHUNK,b-off), step, 0, 0
    require(pos+8+n == path.stat().st_size, 'file size')


def compress(data, level):
    buf = bytearray(z.ZSTD_compressBound(len(data)))
    dest = ct.c_char.from_buffer(buf)
    n = z.ZSTD_compress(ct.byref(dest), len(buf), data, len(data), level)
    require(not z.ZSTD_isError(n), 'compression')
    return memoryview(buf)[:n]


def encode(src, item):
    off,n,mode,r,c = item
    raw = os.pread(src, n, off)
    require(len(raw)==n, 'source')
    sha = hashlib.sha256(raw).hexdigest()
    extra = b''
    if mode == 8:
        tmp = ct.create_string_buffer(n)
        add = ct.create_string_buffer(n//8 + 2*(r+c))
        require(lib.sort8(raw,tmp,add,r,c)==0, 'FP8 dimensions')
        blob,extra = compress(tmp,1),add.raw
    else:
        blob = compress(raw,3)
        if mode != 1:
            tmp = ct.create_string_buffer(n)
            require(lib.planes(raw,tmp,n,mode,0)==0,'planes')
            other = compress(tmp,3)
            if len(other)<len(blob):
                blob = other
            else:
                mode=1
    return [off,n,mode,r,c,sha,len(blob),len(extra)],blob,extra


def decode(record, blob, extra):
    off,n,mode,r,c,sha,length,side = record
    require(len(blob)==length and len(extra)==side and 0<n<=LIMIT, 'frame')
    dst = ct.create_string_buffer(n)
    decoded = dst if mode==1 else ct.create_string_buffer(n)
    if mode==9:
        import fp8
        require(n%256==0 and n==r*c,'FP8 size')
        decoded=fp8.decode(blob,n)
    else:
        require(z.ZSTD_decompress(decoded,n,blob,length)==n,'Zstd frame')
    if mode in (8,9):
        require(n==r*c and side==n//8+2*(r+c),'FP8 side data')
        require(lib.restore8(decoded,dst,extra,r,c)==0,'FP8 inverse')
    elif mode!=1:
        require(lib.planes(decoded,dst,n,mode,1)==0,'inverse planes')
    require(hashlib.sha256(dst).hexdigest()==sha,'restored block checksum')
    return memoryview(dst).cast('B')


def pack(source, dest, asset):
    require(source.stat().st_size==asset['bytes'],'model length')
    dest.mkdir(parents=True,exist_ok=True)
    digest = hashlib.sha256()
    index = []
    with source.open('rb') as f, (dest/'a.pack').open('wb') as a, (dest/'b.pack').open('wb') as b:
        for item in blocks(source):
            rec,blob,side = encode(f.fileno(),item)
            # Verify the actual inverse including the order of all tensor bytes.
            digest.update(decode(rec,bytes(blob),side))
            shard = int(rec[0]>=asset['bytes']//2)
            out = (a,b)[shard]
            index.append([shard,out.tell(),rec])
            out.write(blob)
            out.write(side)
            if len(index)%160==0:
                print('Verified',len(index),'blocks',flush=True)
        require(max(a.tell(),b.tell())<9_900_000_000,'registry layer size')
        print('Verified packed bytes',a.tell()+b.tell(), flush=True)
    require(digest.hexdigest()==asset['sha256'],'checkpoint round trip')
    (dest/'index.json').write_text(json.dumps([1,asset['sha256'],index],separators=(',',':')))


def restore(src,target,asset,threads=4):
    start = time.monotonic()
    version,sha,index=json.loads((src/'index.json').read_bytes())
    require(version==1 and sha==asset['sha256'],'manifest')
    target.parent.mkdir(parents=True,exist_ok=True)
    stamp=target.with_suffix('.verified')
    def signature():
        s=target.stat()
        return [sha,s.st_ino,s.st_size,s.st_mtime_ns]
    if target.is_file() and target.stat().st_size==asset['bytes']:
        if stamp.is_file() and stamp.read_text()==json.dumps(signature()):
            return
        with target.open('rb') as file:
            if hashlib.file_digest(file,'sha256').hexdigest()==sha:
                stamp.write_text(json.dumps(signature()))
                return
    pos=0
    for i,p,record in index:
        off,n,_,_,_,_,length,side=record
        require(i in (0,1) and off==pos and 0<n<=LIMIT and 0<length<=LIMIT*2 and 0<=side<=LIMIT,'index')
        pos+=n
    require(pos==asset['bytes'],'output size')
    tmp=target.with_suffix('.restoring')
    try:
        with (src/'a.pack').open('rb') as a,(src/'b.pack').open('rb') as b,tmp.open('wb') as out:
            def unpack(item):
                i,p,rec=item
                fd=(a,b)[i].fileno()
                length,side=rec[6:]
                raw=decode(rec,os.pread(fd,length,p),os.pread(fd,side,p+length))
                offset=rec[0]
                while raw:
                    written=os.pwrite(out.fileno(),raw,offset)
                    require(written>0,'write')
                    offset+=written
                    raw=raw[written:]
            with cf.ThreadPoolExecutor(max_workers=min(6,max(1,threads))) as pool:
                for _ in pool.map(unpack,index):
                    pass
            require(os.fstat(out.fileno()).st_size==pos,'restored length')
        os.replace(tmp,target)
        stamp.write_text(json.dumps(signature()))
        print('Restored verified weights in %.2f s' % (time.monotonic()-start),flush=True)
    finally:
        tmp.unlink(missing_ok=True)
