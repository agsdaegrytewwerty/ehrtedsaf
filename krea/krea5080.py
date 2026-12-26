"""Packed Krea checkpoint and an optional, SHA-verified Qwen encoder."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import urllib.request

ROOT = Path('/opt/ComfyUI')
SUPPORT = Path('/opt/projectswift-krea')
ENCODER = 'qwen3vl_4b_fp8_scaled.safetensors'
MODEL = 'krea2Sickanime_v10_fp8.safetensors'
LOCK = threading.Lock()


def assets():
    return {a['folder']: a for a in json.loads((SUPPORT / 'assets.json').read_bytes())}


def fetch(asset, target):
    """Publish only completed files. The URL is fixed by the image asset manifest."""
    target.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(asset['url'] + '?download=true',
                                 headers={'User-Agent': 'ProjectSwift-Krea-Builder'})
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                tmp = Path(f.name)
                try:
                    h = hashlib.sha256()
                    with urllib.request.urlopen(req, timeout=120) as response:
                        while data := response.read(4 << 20):
                            if f.tell() + len(data) > asset['bytes']:
                                raise ValueError('Unexpected asset length')
                            h.update(data)
                            f.write(data)
                    if f.tell() != asset['bytes'] or h.hexdigest() != asset['sha256']:
                        raise OSError('Asset verification failed')
                    f.flush()
                    os.replace(tmp, target)
                    return
                finally:
                    tmp.unlink(missing_ok=True)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def ensure_encoder():
    with LOCK:
        item = assets()['text_encoders']
        if item['file'] != ENCODER:
            raise ValueError('Unexpected text encoder')
        path = ROOT / 'models/text_encoders' / ENCODER
        if not path.is_file() or path.stat().st_size != item['bytes']:
            print('Fetching verified Krea encoder for a local worker encode', flush=True)
            fetch(item, path)
        return str(path)


def install(root):
    # Narrow insertions into the pinned Comfy revision. Abort if the call sites change.
    def replace(file, old, new):
        s = file.read_text()
        if s.count(old) != 1:
            raise ValueError('Unexpected Comfy revision in ' + file.name)
        file.write_text(s.replace(old, new))

    replace(root / 'nodes.py',
            'class CLIPLoader:\n    @classmethod\n    def INPUT_TYPES(s):\n        return {"required": { "clip_name": (folder_paths.get_filename_list("text_encoders"), ),',
            'class CLIPLoader:\n    @classmethod\n    def INPUT_TYPES(s):\n'
            '        import krea5080\n'
            '        choices = sorted(set(folder_paths.get_filename_list("text_encoders")) | {krea5080.ENCODER})\n'
            '        return {"required": { "clip_name": (choices, ),')
    replace(root / 'nodes.py',
            '        clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)',
            '        import krea5080\n'
            '        clip_path = (krea5080.ensure_encoder() if clip_name == krea5080.ENCODER else\n'
            '                     folder_paths.get_full_path_or_raise("text_encoders", clip_name))')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['install']:
        install(ROOT)
    elif sys.argv[1:] == ['assets']:
        items = assets()
        tmp = Path('/tmp') / MODEL
        fetch(items['diffusion_models'], tmp)
        from weights import pack
        pack(tmp, Path('/assets/checkpoint'), items['diffusion_models'])
        tmp.unlink()
        for folder in ('vae', 'loras'):
            fetch(items[folder], Path('/assets/models') / folder / items[folder]['file'])
    elif sys.argv[1:] == ['restore']:
        sys.path.insert(0, str(SUPPORT))
        from weights import restore
        restore(SUPPORT/'checkpoint', ROOT/'models/diffusion_models'/MODEL, assets()['diffusion_models'])
    else:
        raise ValueError('Expected install, restore or assets')
