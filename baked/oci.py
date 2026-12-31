from registry import *
import subprocess as sp,tarfile,os,tempfile,concurrent.futures as cf
REG='ghcr.io/'+repo
rev=os.environ['GITHUB_SHA']
OUT=Path(os.environ['RUNNER_TEMP'])/'out'
OUT.mkdir(exist_ok=True)
def digest(p):
    with p.open('rb') as f:return 'sha256:'+hashlib.file_digest(f,'sha256').hexdigest()
def call(*args):
    for i in range(4):
        if sp.run(['oras',*args],timeout=1200).returncode==0:return
        time.sleep(6*(1+i))
    raise RuntimeError(str(args[:2]))
def blob(p,mt):
    h=digest(p)
    call('blob','push',REG+'@'+h,str(p))
    return dict(mediaType=mt,digest=h,size=p.stat().st_size)
def tar_layer(src,name):
    tar=OUT/(name+'.tar')
    with tarfile.open(tar,'w',format=tarfile.GNU_FORMAT) as ar:
        def fix(info):
            info.uid=info.gid=info.mtime=0
            info.uname=info.gname=''
            info.mode=0o755 if info.isdir() else 0o644
            return info
        for p in sorted(src.iterdir()):ar.add(p,arcname=p.name,filter=fix)
    return layer(tar,1)
def layer(tar,level):
    diff=digest(tar)
    p=tar.with_suffix('.zst')
    sp.run(['zstd','-qf','-T1','-'+str(level),tar,'-o',p],check=True)
    l=blob(p,'application/vnd.oci.image.layer.v1.tar+zstd')
    p.unlink()
    tar.unlink()
    return l,diff
def publish(tag,cfg,layers):
    assert all(l['size']<9_900_000_000 for l in layers)
    assert len(layers)==len(cfg['rootfs']['diff_ids'])
    total=sum(l['size'] for l in layers)
    assert total<35000000000,total
    cfg['history']=[dict(created_by='ProjectSwift verified layer') for _ in layers]
    c=OUT/(tag+'.config')
    c.write_text(json.dumps(cfg,separators=(',',':')))
    desc=blob(c,'application/vnd.oci.image.config.v1+json')
    manifest=dict(schemaVersion=2,mediaType='application/vnd.oci.image.manifest.v1+json',config=desc,layers=layers)
    m=OUT/(tag+'.json')
    m.write_text(json.dumps(manifest,separators=(',',':')))
    call('manifest','push','--media-type',manifest['mediaType'],REG+':'+tag+'-'+rev,str(m))
    print('PUBLISHED',tag,digest(m),total,flush=True)
    assert fetch(digest(m),'manifests')==manifest
    return digest(m)
def scratch(tag,records):
    return publish(tag,dict(architecture='amd64',os='linux',config={'Labels':{'org.opencontainers.image.title':'ProjectSwift '+tag}},rootfs=dict(type='layers',diff_ids=[r[1] for r in records])),[r[0] for r in records])
class Parts:
    def __init__(self,folder):
        self.folder=folder
        self.executor=cf.ThreadPoolExecutor(3)
        self.jobs=[]
        self.layout=[]
        self.f=None
    def closepart(self):
        if self.f:
            self.f.close()
            if len(self.jobs)>=3:self.jobs[-3].result()
            self.jobs.append(self.executor.submit(self.finishpart,self.stage,self.f.name))
    def finishpart(self,stage,f):
        result=tar_layer(stage,Path(f).name)
        Path(f).unlink()
        return result
    def append(self,record,data):
        if not self.f or self.f.tell()+len(data)>1300000000:
            self.closepart()
            self.stage=OUT/('stage-%03d'%len(self.jobs))
            target=self.stage/self.folder
            target.mkdir(parents=True)
            self.f=(target/('part-%03d.dat'%len(self.jobs))).open('wb')
            self.layout.append([])
        self.layout[-1].append([self.f.tell(),len(data),*record])
        self.f.write(data)
    def finish(self,meta,tag):
        self.closepart()
        self.executor.shutdown()
        results=[job.result() for job in self.jobs]
        stage=OUT/'metadata'
        root=stage/self.folder
        root.mkdir(parents=True)
        (root/'layout.json').write_text(json.dumps(dict(meta,parts=self.layout),separators=(',',':')))
        results.append(tar_layer(stage,'metadata'))
        return scratch(tag,results)
