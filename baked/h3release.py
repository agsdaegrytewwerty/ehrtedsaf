from base import *
import shutil,sys
import boot
data_key=Path('baked/data.digest').read_text().strip()
cfg,records=base(image)
parts_cfg,parts=base(data_key)
assert parts_cfg['config']['Labels']['org.opencontainers.image.title']=='ProjectSwift h3-data-v1'
assert 31600000000<sum(x[0]['size'] for x in parts)<31700000000
def getpart(i):
    l=parts[i][0]
    p=fetch(l['digest'],dest=OUT/f'part-{i}.zst')
    cmd=sp.Popen(['zstd','-dcq',p],stdout=sp.PIPE)
    sp.run(['tar','-xf','-','-C',str(staging)],stdin=cmd.stdout,check=True)
    assert cmd.wait()==0
    p.unlink()
    print('Checked H3 image layer',i,flush=True)
staging=OUT/'check'
staging.mkdir()
folder=OUT/'launcher'
helper=folder/'opt/swift-h3'
nodes=folder/'opt/ComfyUI/custom_nodes'
helper.mkdir(parents=True)
for name in ['projectswift_h3_routes','projectswift_h3_fast']:(nodes/name).mkdir(parents=True)
site=folder/'opt/ComfyUI/venv/lib/python3.12/site-packages'
sp.run([sys.executable,'-m','pip','install','--no-cache-dir','--no-deps','--target',str(site),'--only-binary=:all:','--no-compile','cryptography==48.0.1'],check=True)
sp.run([sys.executable,'-c',f'import sys; sys.path.insert(0,"{site}"); from cryptography.hazmat.primitives.ciphers.aead import AESGCM'],check=True)
for src in ['boot.py','layout.so','codec.so','weights.py']:shutil.copy('baked/'+src,helper)
shutil.copy('h3compact/assets.json',helper/'models.json')
shutil.copy('h3compact/assets.json',nodes/'projectswift_h3_routes/h3_runtime.json')
shutil.copy('baked/routes.py',nodes/'projectswift_h3_routes/__init__.py')
shutil.copy('baked/register.py',nodes/'projectswift_h3_fast/__init__.py')
with cf.ThreadPoolExecutor(5) as pool:
    clean=pool.submit(lean,fetch(image,'manifests'))
    list(pool.map(getpart,range(len(parts))))
    records[7]=clean.result()
assets=staging/'opt/swift-h3/assets'
assert json.loads((assets/'layout.json').read_bytes())['source']==pack
boot.HERE=helper
boot.restore(assets,staging/'cache/transformer-3',staging/'models',threads=3)
print('Verified offline boot, checking warm restart')
boot.restore(assets,staging/'cache/transformer-3',staging/'models',threads=3)
cfg['config']['Cmd']=['/opt/ComfyUI/venv/bin/python','-B','/opt/swift-h3/boot.py']
final=[r for i,r in enumerate(records) if i not in (17,18,19,20)]
release('h3-only',cfg,final+parts+[tar_layer(folder,'launch')])
