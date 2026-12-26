"""Persist checked choices by software stack, model, GPU, and canvas shape."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def identifier(match, bits):
    config = {
        k: match[k] for k in ("kit", "gpu", "torch", "cuda", "comfy", "width", "height", "frames", "stack")
    }
    config["packing"] = bits
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def read(cache, key):
    file = cache / "plans" / (key + ".json")
    if not file.exists():
        return {}
    try:
        value = json.loads(file.read_bytes())
        if value["key"] != key or value["exact"] is not True:
            return {}
        plans = value["choices"]
        if isinstance(plans, dict) and all(isinstance(x, str) for x in plans.values()):
            return plans
    except (KeyError, ValueError, TypeError):
        pass
    return {}


def publish(cache, record, report):
    if (
        not report["exact"]
        or not record["complete"]
        or record["variant"] != "combined"
        or not report["clips"]
        or not all(x["exact"] for x in report["clips"])
    ):
        raise ValueError("Only publish choices after a complete, exact comparison")
    key = record["tuning_key"]
    choices = read(cache, key)
    for source in [record["kernels"], *(r.get("tile_plans", {}) for r in record["clips"])]:
        choices.update(
            {
                k: v["selected"]
                for k, v in source.items()
                if k.startswith(("mlp/", "blocks/", "attention/", "rms/", "vae/"))
            }
        )
    dest = cache / "plans" / (key + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as f:
        json.dump(dict(key=key, exact=True, choices=choices), f, indent=2)
    try:
        os.replace(f.name, dest)
    finally:
        Path(f.name).unlink(missing_ok=True)
    return dest
