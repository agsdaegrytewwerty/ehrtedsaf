"""Fetch missing image-layer parts and VAEs, checking every file before use."""
import hashlib
import json
import sys
from pathlib import Path
import urllib.request

support = Path('/opt/projectswift-h3')
encoder_only = '--encoder-only' in sys.argv
video_only = '--video-only' in sys.argv
if encoder_only and video_only:
    raise SystemExit('Choose either --encoder-only or --video-only')
parts_dir = support / 'model-parts'
plan = json.loads((parts_dir / 'parts.json').read_text())
offset = 0
for part in ([] if encoder_only else plan['parts']):
    path = parts_dir / part['file']
    size = part['bytes']
    if not path.exists():
        url = f"https://huggingface.co/{plan['repo']}/resolve/{plan['revision']}/{plan['file']}"
        req = urllib.request.Request(url, headers={'Range': f'bytes={offset}-{offset + size - 1}'})
        temporary = path.with_suffix(path.suffix + '.partial')
        print('Fetching remaining model part', part['file'], flush=True)
        digest, count = hashlib.sha256(), 0
        with urllib.request.urlopen(req, timeout=180) as source, temporary.open('wb') as target:
            if source.status != 206:
                raise RuntimeError('Model server did not honor the requested byte range')
            while count < size:
                chunk = source.read(min(4 * 1024 * 1024, size - count))
                if not chunk:
                    raise RuntimeError('Truncated model part')
                count += len(chunk)
                digest.update(chunk)
                target.write(chunk)
        if count != size or digest.hexdigest() != part['sha256']:
            raise RuntimeError('Model part failed verification')
        temporary.replace(path)
    offset += size

models = json.loads((support / 'h3_runtime.json').read_text())['models']
for model in models:
    if model['folder'] not in ('vae', 'text_encoders') or 'worker' not in model['roles']:
        continue
    if encoder_only and model['folder'] != 'text_encoders':
        continue
    if video_only and model['folder'] == 'text_encoders':
        continue
    target = Path('/opt/ComfyUI/models') / model['folder'] / Path(model['file']).name
    if target.exists() and target.stat().st_size == model['bytes']:
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.partial')
    url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{model['file']}"
    digest, count = hashlib.sha256(), 0
    print('Fetching', target.name, flush=True)
    with urllib.request.urlopen(url, timeout=180) as source, temporary.open('wb') as output:
        while data := source.read(4 * 1024 * 1024):
            output.write(data)
            count += len(data)
            digest.update(data)
    if count != model['bytes'] or digest.hexdigest() != model['sha256']:
        raise RuntimeError('VAE failed verification')
    temporary.replace(target)
