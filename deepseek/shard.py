#!/usr/bin/env python3
"""Prepare a single llama.cpp RPC tensor cache from HTTP ranges of a GGUF."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.request

from gguf import GGUFReader

MODEL_SIZE = 47447306496
URL = ("https://huggingface.co/lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E-GGUF/resolve/"
       "22b67db7dc99aa82e45e32042f933181067bb6cf/GLM-5.3-Flash-Coder-RCO-152E-IQ2_XXS.gguf")
HEADER_SIZE = 16 * 1024 * 1024
CACHE_MIN = 10 * 1024 * 1024
LAYER_CUTS = [0, 7, 11, 15, 19, 23, 28, 32, 37, 41, 46]


def fetch_range(start, size, destination):
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + size - 1}", "User-Agent": "deepseek-shards/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        expected = f"bytes {start}-{start + size - 1}/{MODEL_SIZE}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise RuntimeError(f"Unexpected range response: {response.status} {response.headers.get('Content-Range')}")
        left = size
        while left:
            chunk = response.read(min(left, 1024 * 1024))
            if not chunk:
                raise RuntimeError(f"Incomplete tensor: {left} bytes missing")
            destination.write(chunk)
            left -= len(chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True, choices=range(1, 11))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-tool", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="test only: stop after this many tensors")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile() as index:
        fetch_range(0, HEADER_SIZE, index)
        index.flush()
        os.ftruncate(index.fileno(), MODEL_SIZE)  # sparse: GGUFReader reads header and tensor descriptors
        reader = GGUFReader(index.name)
        block_count = reader.fields.get("glm5-next.block_count")
        if block_count is None or int(block_count.parts[-1][0]) != 45:
            raise RuntimeError("Unexpected model architecture or block count")
        # llama.cpp assigns 45 transformer blocks plus output to devices.
        # These cuts match --tensor-split 6.5,4,4,4,4,5,4,5,4,5.5.
        start = LAYER_CUTS[args.shard - 1]
        end = min(45, LAYER_CUTS[args.shard])
        tensors = []
        for tensor in reader.tensors:
            match = re.match(r"blk\.(\d+)\.", tensor.name)
            if ((match and start <= int(match.group(1)) < end) or
                    (args.shard == 10 and tensor.name == "output.weight")) and tensor.n_bytes > CACHE_MIN:
                tensors.append((tensor.name, int(tensor.data_offset), int(tensor.n_bytes)))
    print(f"shard={args.shard} layers=[{start},{end}) tensors={len(tensors)} bytes={sum(x[2] for x in tensors)}", flush=True)
    manifest = []
    for i, (name, offset, size) in enumerate(tensors):
        if args.limit and i >= args.limit:
            break
        temp = args.output / f".tensor-{i}.tmp"
        try:
            for attempt in range(3):
                try:
                    with temp.open("wb") as f:
                        fetch_range(offset, size, f)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    print(f"retrying {name} after failed download", flush=True)
                    time.sleep(2 ** attempt)
            digest = subprocess.check_output([str(args.hash_tool.resolve()), str(temp)], text=True).strip()
            if not re.fullmatch(r"[0-9a-f]{16}", digest):
                raise RuntimeError("Invalid FNV digest")
            target = args.output / digest
            if target.exists() and target.stat().st_size != size:
                raise RuntimeError("Cache hash collision")
            temp.replace(target)
            manifest.append({"name": name, "offset": offset, "size": size, "fnv64": digest})
            print(f"cached {name} ({size} bytes)", flush=True)
        finally:
            temp.unlink(missing_ok=True)
    args.manifest.write_text(json.dumps({"shard": args.shard, "layers": [start, end], "tensors": manifest}, indent=2) + "\n")


if __name__ == "__main__":
    main()
