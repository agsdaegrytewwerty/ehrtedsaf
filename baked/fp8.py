import ctypes as c
import hashlib,struct
from pathlib import Path
lib=c.CDLL(str(Path(__file__).with_name('libfp8.so').resolve()))
for fn in (lib.pack8,lib.unpack8):
    fn.argtypes=[c.c_void_p,c.c_uint,c.c_void_p,c.c_uint]
def decode(data,n):
    out=c.create_string_buffer(n)
    view=memoryview(data).cast('B')
    ptr=0
    for start in range(0,n,n//64):
        length,=struct.unpack_from('<I',view,ptr)
        ptr+=4
        assert ptr+length<=len(view)
        if lib.unpack8(bytes(view[ptr:ptr+length]),length,c.byref(out,start),n//64)!=0:raise ValueError('Bad FP8 block')
        ptr+=length
    if ptr!=len(view):raise ValueError('Bad FP8 length')
    return out
def encode(buf,n):
    assert n%256==0
    dst=c.create_string_buffer(n//32+512)
    parts=[]
    for start in range(0,n,n//64):
        size=lib.pack8(c.byref(buf,start),n//64,dst,len(dst))
        assert size>0
        parts.extend((struct.pack('<I',size),dst[:size]))
    raw=b''.join(parts)
    assert memoryview(decode(raw,n)).cast('B')==memoryview(buf).cast('B')
    return raw
