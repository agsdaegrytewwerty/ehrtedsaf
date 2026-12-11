"""Stream and verify a model, retaining only the first four image layers."""
import hashlib
import json
from pathlib import Path
import urllib.request

plan = json.loads(Path('/opt/projectswift-h3/h3_runtime.json').read_text())['models'][0]
root = Path('/assets')
root.mkdir(parents=True, exist_ok=True)
url = f"https://huggingface.co/{plan['repo']}/resolve/{plan['revision']}/{plan['file']}"
whole, parts, offset = hashlib.sha256(), [], 0
with urllib.request.urlopen(url, timeout=180) as response:
    while offset < plan['bytes']:
        number = len(parts)
        name = f"{plan['file']}.part{number:02d}"
        length = min(7_000_000_000, plan['bytes'] - offset)
        digest = hashlib.sha256()
        target = (root / name).open('wb') if number < 4 else None
        try:
            count = 0
            while count < length:
                data = response.read(min(4 * 1024 * 1024, length - count))
                if not data:
                    raise RuntimeError('Incomplete model stream')
                if target:
                    target.write(data)
                digest.update(data)
                whole.update(data)
                count += len(data)
                offset += len(data)
        finally:
            if target:
                target.close()
        parts.append({'file': name, 'bytes': count, 'sha256': digest.hexdigest()})
        print('verified streamed part', number, count, flush=True)
    if response.read(1) or whole.hexdigest() != plan['sha256']:
        raise RuntimeError('Model length or checksum mismatch')
(root / 'parts.json').write_text(json.dumps({**plan, 'filename': plan['file'], 'parts': parts}, indent=2) + '\n')
