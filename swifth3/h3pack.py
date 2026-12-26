"""Portable, read-only H3 transformer packages. No pickled objects or external paths."""

import hashlib
import json
import math
import shutil
import struct
import tempfile
import threading
import weakref
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .packets import LAYOUT, SHAPES, Planes, QuantizedTensor, geometry, packet, restore

FORMAT = 2
EXPECTED = {f"blocks.{i}.{name}.weight": shape for i in range(50) for name, shape in SHAPES.items()}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bytes_of(t):
    return memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())


def original_header(source):
    with source.open("rb") as f:
        raw = f.read(8)
        n = struct.unpack("<Q", raw)[0]
        if n == 0 or n > 100_000_000:
            raise ValueError("Invalid safetensors header")
        return raw + f.read(n)


def describe(path):
    content = (path / "index.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != (path / "index.sha256").read_text().strip():
        raise ValueError("Corrupt packed index")
    idx = json.loads(content)
    if idx.get("format") != FORMAT or idx.get("bits") not in (3, 4):
        raise ValueError("Unknown packed H3 format")
    return idx


def create(source, target, bits, expected_sha, device, spec=EXPECTED):
    if target.exists():
        raise FileExistsError(target)
    if sha(source) != expected_sha:
        raise ValueError("Wrong source checkpoint")
    target.parent.mkdir(parents=True, exist_ok=True)
    head = original_header(source)
    index = dict(
        format=FORMAT,
        original_sha256=expected_sha,
        original_bytes=source.stat().st_size,
        header_sha256=hashlib.sha256(head).hexdigest(),
        bits=bits,
        tensors=[],
        packed=0,
        original=0,
    )
    with tempfile.TemporaryDirectory(prefix=".packing-", dir=target.parent) as stage:
        root = Path(stage) / "data"
        root.mkdir()
        (root / "source.header").write_bytes(head)
        with safe_open(str(source), framework="pt", device="cpu") as f:
            others = {k: f.get_tensor(k) for k in f.keys() if k not in spec}
            save_file(others, str(root / "rest.safetensors"), metadata=f.metadata())
            index["rest_sha256"] = sha(root / "rest.safetensors")
            del others
            for i, (name, shape) in enumerate(spec.items()):
                w = f.get_tensor(name).to(device)
                if tuple(w.shape) != tuple(shape):
                    raise ValueError("Wrong source geometry for " + name)
                qt = packet(w, bits, i)
                raw = qt._qdata.cpu()
                if raw.numel() >= w.nbytes:
                    raise ValueError("Weight packing increased size")
                if spec is EXPECTED and shutil.disk_usage(root).free < raw.numel() + 2**30:
                    raise RuntimeError("Insufficient SSD space to finish packing")
                file = root / f"{i:03}.bin"
                if file.write_bytes(bytes_of(raw)) != raw.numel():
                    raise IOError("Short weight write")
                index["tensors"].append(
                    dict(
                        name=name,
                        shape=list(shape),
                        base=qt._params.base,
                        spills=qt._params.spills,
                        sha256=hashlib.sha256(bytes_of(raw)).hexdigest(),
                    )
                )
                index["original"] += w.nbytes
                index["packed"] += raw.numel()
                del qt, w, raw
                if (i + 1) % 20 == 0:
                    print("Packed and verified", i + 1, flush=True)
        (root / "index.json").write_text(json.dumps(index, indent=2))
        (root / "index.sha256").write_text(sha(root / "index.json") + "\n")
        # Verify the stored bytes, including the uncompressed projections, before publication.
        verify(root, expected_sha, device, spec)
        if target.exists():
            raise FileExistsError(target)
        root.rename(target)
    return index


def read_index(root, expected_sha, spec=EXPECTED):
    idx = describe(root)
    if idx["original_sha256"] != expected_sha or sha(root / "source.header") != idx["header_sha256"]:
        raise ValueError("Packed model provenance mismatch")
    if sha(root / "rest.safetensors") != idx["rest_sha256"]:
        raise ValueError("Corrupt H3 sidecar")
    if [x["name"] for x in idx["tensors"]] != list(spec):
        raise ValueError("Projection list mismatch")
    return idx


def projection(root, index, i, spec=EXPECTED, direct=False):
    item = index["tensors"][i]
    name = item["name"]
    shape = tuple(spec[name])
    n = math.prod(shape)
    bits = index["bits"]
    base, spills = item["base"], item["spills"]
    if (
        type(base) != int
        or type(spills) != int
        or not 0 <= spills <= n
        or not 0 <= base <= 257 - (1 << bits)
        or list(shape) != item["shape"]
    ):
        raise ValueError("Invalid packet metadata")
    a, b = geometry(n, bits)
    path = root / f"{i:03}.bin"
    if path.stat().st_size != b + spills:
        raise ValueError("Truncated weight file")
    raw = torch.from_file(str(path), shared=False, size=b + spills, dtype=torch.uint8)
    if hashlib.sha256(bytes_of(raw)).hexdigest() != item["sha256"]:
        raise ValueError("Corrupt packed weight")
    offsets = raw[a:b].view(torch.int32)
    if offsets[0] != 0 or offsets[-1] != spills:
        raise ValueError("Invalid escape boundaries")
    if direct:
        from comfy.memory_management import TensorFileSlice

        storage = raw.untyped_storage()
        reader = path.open("rb", buffering=0)
        weakref.finalize(storage, reader.close)
        storage._comfy_tensor_file_slice = TensorFileSlice(reader, threading.Lock(), 0, len(raw))
    params = Planes.Params(torch.empty(0), torch.bfloat16, shape, base, bits, spills, i)
    return QuantizedTensor(raw, LAYOUT, params)


def verify(root, expected_sha, device, spec=EXPECTED):
    idx = read_index(root, expected_sha, spec)
    raw = (root / "source.header").read_bytes()
    if len(raw) < 8 or struct.unpack("<Q", raw[:8])[0] != len(raw) - 8:
        raise ValueError("Damaged header")
    header = json.loads(raw[8:])
    header.pop("__metadata__", None)
    digest = hashlib.sha256(raw)
    ids = {name: i for i, name in enumerate(spec)}
    other = load_file(str(root / "rest.safetensors"), device="cpu")
    if set(other) & set(spec) or set(header) != set(spec) | set(other):
        raise ValueError("Missing model tensors")
    offset = 0
    for name in sorted(header, key=lambda name: header[name]["data_offsets"][0]):
        if name in ids:
            qt = projection(root, idx, ids[name], spec)
            value = restore(qt._qdata.to(device), qt._params)
            del qt
        else:
            value = other[name]
        if header[name]["shape"] != list(value.shape) or header[name]["data_offsets"] != [
            offset,
            offset + value.nbytes,
        ]:
            raise ValueError("Source layout mismatch")
        digest.update(bytes_of(value))
        offset += value.nbytes
        del value
    if offset + len(raw) != idx["original_bytes"] or digest.hexdigest() != expected_sha:
        raise ValueError("Restored bytes differ from the original checkpoint")
    return digest.hexdigest()


def placeholders(state, spec=EXPECTED):
    # Comfy model discovery reads sizes and dtypes. Dynamic assignment binds the
    # actual compressed data immediately after inspection, before any GPU load.
    scalar = torch.empty(1, dtype=torch.bfloat16)
    for key, shape in spec.items():
        if key in state:
            raise ValueError("Projection duplicated in sidecar")
        state[key] = scalar.expand(shape)
    return state


def attach(model, root, idx, spec=EXPECTED):
    for i, (name, shape) in enumerate(spec.items()):
        layer = model.get_submodule(name.removesuffix(".weight"))
        if (
            tuple(layer.weight.shape) != tuple(shape)
            or layer.bias is not None
            or layer.weight.device.type != "cpu"
            or layer.weight.dtype != torch.bfloat16
            or hasattr(layer, "_v")
        ):
            raise ValueError("Unexpected projection at " + name)
        w = projection(root, idx, i, spec, direct=True)
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
    return len(spec)


def load(root, expected_sha):
    import resource

    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils

    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if limit != resource.RLIM_INFINITY and limit < len(EXPECTED) + 80:
        raise ValueError("Too few open file descriptors")
    idx = read_index(root, expected_sha)
    rest, meta = comfy.utils.load_torch_file(str(root / "rest.safetensors"), return_metadata=True)
    patcher = comfy.sd.load_diffusion_model_state_dict(placeholders(rest), metadata=meta)
    if patcher is None or not patcher.is_dynamic() or patcher.loaded_size():
        raise RuntimeError("Expected an unloaded dynamic H3 patcher")
    verified = attach(patcher.model.diffusion_model, root, idx)
    patcher.size = mm.module_size(patcher.model)
    return patcher, dict(
        mode="persistent",
        bits=idx["bits"],
        verified=verified,
        packed=idx["packed"],
        original=idx["original"],
        stored_bytes=sum(p.stat().st_size for p in root.iterdir()),
    )
