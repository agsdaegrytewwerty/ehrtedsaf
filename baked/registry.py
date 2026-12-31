"""Read only the two pinned, public Project Swift artifacts."""
import hashlib,json,time,urllib.request as http
from pathlib import Path
repo='agsdaegrytewwerty/projectswift-comfyui'
image='sha256:a96f239f10b980f7713de0e074f92db02b3b06d5b01a5cd40b32c0447a00e603'
pack='sha256:5af5b861b8d939d02f007ce8a94264a5303d22c94e8c6e9907b9d1f620fc55ef'
def sha(b):
    return 'sha256:'+hashlib.sha256(b).hexdigest()
def fetch(digest,kind='blobs',dest=None):
    for retry in range(5):
        try:
            token=json.load(http.urlopen('https://ghcr.io/token?service=ghcr.io&scope=repository:'+repo+':pull',timeout=30))['token']
            req=http.Request('https://ghcr.io/v2/'+repo+'/'+kind+'/'+digest,headers={'Accept':'application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json'})
            req.add_unredirected_header('Authorization','Bearer '+token)
            with http.urlopen(req,timeout=90) as f:
                if dest is None:
                    b=f.read(8<<20)
                    assert sha(b)==digest
                    return json.loads(b)
                h=hashlib.sha256()
                with dest.open('wb') as out:
                    while b:=f.read(2<<20):
                        h.update(b)
                        out.write(b)
                assert 'sha256:'+h.hexdigest()==digest
                return dest
        except Exception as exc:
            print('Retry',digest[:18],type(exc).__name__,flush=True)
            if retry==4: raise
            time.sleep(2**retry)
