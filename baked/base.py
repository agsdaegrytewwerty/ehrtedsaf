from oci import *
krea='sha256:2e5e834bd6cbadab6fe10b3de26ed1df82427dcdfb3c886de8dcc84d19dadcd0'
def lean(img):
    l=img['layers'][7]
    assert l['digest'].startswith('sha256:71d8b6605975cf90')
    path=fetch(l['digest'],dest=OUT/'dependencies.zst')
    old=OUT/'old.tar'
    clean=OUT/'clean.tar'
    sp.run(['zstd','-qdf',path,'-o',old],check=True)
    count=0
    with tarfile.open(old) as src,tarfile.open(clean,'w',format=tarfile.PAX_FORMAT) as out:
        for m in src:
            if m.isfile() and '/site-packages/comfyui_workflow_templates_media_' in m.name and '.dist-info/' not in m.name and not m.name.endswith('.py'):
                count+=1
            else:out.addfile(m,src.extractfile(m) if m.isfile() else None)
    assert count==876
    print('Omitted template media',count,flush=True)
    old.unlink()
    path.unlink()
    return layer(clean,3)
def base(key):
    img=fetch(key,'manifests')
    cfg=fetch(img['config']['digest'])
    return cfg,list(zip(img['layers'],cfg['rootfs']['diff_ids'],strict=True))
def release(tag,cfg,layers):
    cfg['config']['Labels']['org.opencontainers.image.title']='Swift '+tag
    cfg['config']['Labels']['org.opencontainers.image.revision']=rev
    cfg['rootfs']['diff_ids']=[h for l,h in layers]
    return publish(tag,cfg,[l for l,h in layers])
