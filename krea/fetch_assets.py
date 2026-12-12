"""Fetch verified Krea assets, splitting the large checkpoint for GHCR."""
import hashlib,json,pathlib,urllib.request
assets=json.loads(pathlib.Path('/opt/projectswift-krea/assets.json').read_text())
for asset in assets:
    big=asset['folder']=='diffusion_models'
    paths=[pathlib.Path('/assets/parts/part00'),pathlib.Path('/assets/parts/part01')] if big else [pathlib.Path('/assets/models')/asset['folder']/asset['file']]
    for path in paths:path.parent.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256();count=0;index=0;target=paths[0].open('wb');split=7*1024**3
    print('Downloading',asset['file'],flush=True)
    try:
        request=urllib.request.Request(asset['url']+'?download=true',headers={'User-Agent':'ProjectSwift-Krea-Builder'})
        with urllib.request.urlopen(request,timeout=180) as response:
            while chunk:=response.read(1024*1024):
                if big and count==split:target.close();index=1;target=paths[1].open('wb')
                digest.update(chunk);target.write(chunk);count+=len(chunk)
    finally:target.close()
    if count!=asset['bytes'] or digest.hexdigest()!=asset['sha256']:
        raise RuntimeError('Asset integrity mismatch: '+asset['file'])
    print('Verified',asset['file'],count,flush=True)
