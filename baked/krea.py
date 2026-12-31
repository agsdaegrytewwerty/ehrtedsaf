from base import *
import sys,ctypes as c,shutil
sys.path.insert(0,'compact')
import weights as w, fp8
cfg,ls=base(image)
icfg,il=base(krea)
assert [l[0]['digest'] for l in ls[:22]]==[l[0]['digest'] for l in il[:22]]
def download(i):
    path=fetch(ls[i][0]['digest'],dest=OUT/f'k{i}.zst')
    file=OUT/('source'+str(i))
    proc=sp.Popen(['zstd','-qdc',path],stdout=sp.PIPE)
    with file.open('wb') as out:sp.run(['tar','-xOf','-'],stdin=proc.stdout,stdout=out,check=True)
    assert proc.wait()==0
    path.unlink()
    return file
with cf.ThreadPoolExecutor(4) as pool:
    clean=pool.submit(lean,fetch(image,'manifests'))
    a,b,index=list(pool.map(download,[17,18,19]))
    filtered=clean.result()
v,sha0,entries=json.loads(index.read_bytes())
item=json.loads(Path('krea/assets.json').read_bytes())[0]
assert v==1 and sha0==item['sha256']
folders=[]
for n in ['a','b','index']:
    root=OUT/n/'opt/projectswift-krea/checkpoint'
    root.mkdir(parents=True)
    folders.append(root)
converted=[]
digest0=hashlib.sha256()
before=after=changes=0
with a.open('rb') as sa,b.open('rb') as sb,(folders[0]/'a.pack').open('wb') as da,(folders[1]/'b.pack').open('wb') as db:
    for i,(part,off,rec) in enumerate(entries):
        src=(sa,sb)[part]
        dst=(da,db)[part]
        assert src.tell()==off
        _,n,mode,r,col,hash0,length,tail=rec
        data=src.read(length)
        side=src.read(tail)
        before+=length+tail
        if mode==8:
            tmp=c.create_string_buffer(n)
            assert w.z.ZSTD_decompress(tmp,n,data,length)==n
            alt=fp8.encode(tmp,n)
            if len(alt)<length:
                rec[2]=9
                rec[6]=len(alt)
                data=alt
                changes+=1
        digest0.update(w.decode(rec,data,side))
        converted.append([part,dst.tell(),rec])
        dst.write(data)
        dst.write(side)
        after+=len(data)+len(side)
        if i%150==0:print('Krea check',i,changes,before-after,flush=True)
assert digest0.hexdigest()==sha0 and before>after and changes>0
print('KREA VERIFIED',sha0,changes,before,after,flush=True)
(folders[2]/'index.json').write_text(json.dumps([v,sha0,converted],separators=(',',':')))
assets=OUT/'index/opt/projectswift-krea'
for f in ['baked/fp8.py','baked/libfp8.so','compact/weights.py']:shutil.copy(f,assets)
with cf.ThreadPoolExecutor(3) as pool:packed=list(pool.map(lambda n:tar_layer(OUT/n,'new-'+n),['a','b','index']))
for tag,config,records in [('krea-5080-lean',icfg,il),('hybrid-lean',cfg,ls)]:
    records[7]=filtered
    records[17:20]=packed
    release(tag,config,records)
