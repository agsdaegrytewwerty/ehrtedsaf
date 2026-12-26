"""Bit-preserving BF16 weight transport for the standalone H3 process."""

import gc
import math
import shutil
import tempfile
import threading
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from comfy_kitchen.tensor import QuantizedLayout, QuantizedTensor, register_layout_class
from comfy_kitchen.tensor.base import BaseLayoutParams

from .device import kernels

LAYOUT = "H3BF16PlanesV1"
SHAPES = {
    "attn.qkv_proj": (21504, 5376),
    "attn.out_proj": (5376, 7168),
    "mlp.fc1": (28672, 5376),
    "mlp.fc2": (5376, 14336),
}
_counter = ContextVar("h3_packet_counts", default=None)


def geometry(n, bits):
    if bits not in (3, 4) or n % 256 or not 0 < n < 2**30:
        raise ValueError("Invalid matrix length or exponent code width")
    offsets = n + n // 8 * bits
    return offsets, offsets + (n // 256 + 1) * 4


def cpu_packet(x, bits, base=None):
    """Reference encoder, used only by fixtures."""
    import numpy as np

    n = x.numel()
    geometry(n, bits)
    u = x.view(torch.int16).numpy().view("<u2").reshape(-1)
    e = ((u >> 7) & 255).astype(np.uint8)
    sf = ((u & 127) | ((u >> 8) & 128)).astype(np.uint8)
    escape = (1 << bits) - 1
    if base is None:
        base = int(np.convolve(np.bincount(e, minlength=256), np.ones(escape), "valid").argmax())
    code = np.minimum(e - np.uint8(base), escape)
    mask = code == escape
    offsets = np.r_[0, mask.reshape(-1, 256).sum(1).cumsum()].astype("<i4")
    planes = [np.packbits((code >> k) & 1, bitorder="little") for k in range(bits)]
    raw = np.concatenate([sf, *planes, offsets.view(np.uint8), e[mask]])
    return base, torch.from_numpy(raw)


def restore(data, params):
    n = math.prod(params.orig_shape)
    bits = params.bits
    a, b = geometry(n, bits)
    if (
        data.ndim != 1
        or data.dtype != torch.uint8
        or not data.is_contiguous()
        or not 0 <= params.base <= 256 - ((1 << bits) - 1)
        or data.numel() != b + params.spills
        or not 0 <= params.spills <= n
        or params.orig_dtype != torch.bfloat16
    ):
        raise ValueError("Invalid lossless H3 weight")
    if data.is_cuda:
        out = torch.empty(params.orig_shape, device=data.device, dtype=torch.bfloat16)
        kernels(data.device).launch("decode", (n // 256, 1), data, out, n, params.base, bits, params.spills)
        return out
    import numpy as np

    raw = data.numpy()
    offsets = raw[a:b].view("<i4")
    code = np.zeros(n, np.uint8)
    for k, row in enumerate(raw[n:a].reshape(bits, -1)):
        code |= np.unpackbits(row, bitorder="little") << k
    escaped = code == ((1 << bits) - 1)
    if (
        offsets[0] != 0
        or offsets[-1] != len(raw) - b
        or not np.array_equal(np.diff(offsets), escaped.reshape(-1, 256).sum(1))
    ):
        raise ValueError("Bad packet offsets")
    e = code.astype("<u2") + params.base
    e[escaped] = raw[b:]
    sf = raw[:n].astype("<u2")
    u = ((sf & 128) << 8) | (e << 7) | (sf & 127)
    return torch.from_numpy(u.view("<i2")).view(torch.bfloat16).reshape(params.orig_shape)


class Planes(QuantizedLayout):
    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        base: int
        bits: int
        spills: int
        index: int

    @classmethod
    def quantize(cls, *args, **kwargs):
        raise RuntimeError("No arithmetic quantization in H3 transport")

    @classmethod
    def supports_fast_matmul(cls):
        return False

    @classmethod
    def dequantize(cls, qdata, params):
        hits = _counter.get()
        if hits is not None:
            hits[params.index] += 1
        return restore(qdata, params)

    @classmethod
    def get_plain_tensors(cls, qtensor):
        return qtensor._qdata, qtensor._params.scale

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        return {"_h3_planes": qdata, "_scale": params.scale}


register_layout_class(LAYOUT, Planes)


@contextmanager
def track():
    hits = [0] * 200
    token = _counter.set(hits)
    try:
        yield hits
    finally:
        _counter.reset(token)


def cuda_packet(x, bits, base=None):
    n = x.numel()
    a, b = geometry(n, bits)
    if base is None:
        # Bounded, uniformly spaced sample. The window only affects length.
        u = x.view(torch.int16).view(-1)[:: max(1, n // 524288)].int()
        hist = torch.histc(((u >> 7) & 255).float(), bins=256, min=0, max=255)
        base = int(hist.unfold(0, (1 << bits) - 1, 1).sum(-1).argmax())
    if not 0 <= base <= 256 - ((1 << bits) - 1):
        raise ValueError("Invalid exponent base")
    g = n // 256
    lib = kernels(x.device)
    lengths = torch.empty(g, dtype=torch.int32, device=x.device)
    lib.launch("counts", (g, 1), x, lengths, base, bits)
    offsets = lengths.cumsum(0, dtype=torch.int32)
    tail = int(offsets[-1])
    data = torch.empty(b + tail, dtype=torch.uint8, device=x.device)
    table = data[a:b].view(torch.int32)
    table[0] = 0
    table[1:].copy_(offsets)
    lib.launch("encode", (g, 1), x, data, n, base, bits)
    return base, data


def packet(x, bits, index):
    if x.dtype != torch.bfloat16 or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("Unmodified contiguous BF16 weight required")
    base, data = (cuda_packet if x.is_cuda else cpu_packet)(x, bits)
    _, b = geometry(x.numel(), bits)
    # BaseLayoutParams requires a scale tensor. There is no scale here. Leaving
    # it empty avoids copying a scalar synchronously for each host file read.
    p = Planes.Params(
        torch.empty(0, dtype=torch.float32, device=x.device),
        torch.bfloat16,
        tuple(x.shape),
        base,
        bits,
        data.numel() - b,
        index,
    )
    qt = QuantizedTensor(data, LAYOUT, p)
    if not torch.equal(qt.dequantize().view(torch.int16), x.view(torch.int16)):
        raise RuntimeError(f"Weight {index} failed bitwise reconstruction")
    return qt


def mapped(qt, directory):
    from comfy.memory_management import TensorFileSlice

    raw = qt._qdata.cpu()
    # The mapping survives unlink, and the OS releases it when the process exits.
    with tempfile.NamedTemporaryFile(dir=directory) as f:
        if f.write(memoryview(raw.numpy())) != raw.numel():
            raise IOError("Short packet write")
        f.flush()
        view = torch.from_file(f.name, shared=False, size=raw.numel(), dtype=torch.uint8)
        # Keep the fast host-buffer reader that Comfy uses for safetensors.
        # Its file handle remains private after unlink and follows this storage.
        reader = open(f.name, "rb", buffering=0)
        storage = view.untyped_storage()
        weakref.finalize(storage, reader.close)
        storage._comfy_tensor_file_slice = TensorFileSlice(reader, threading.Lock(), 0, raw.numel())
    if not torch.equal(view, raw):
        raise IOError("Packed storage mismatch")
    return QuantizedTensor(view, LAYOUT, qt._params.to_device(torch.device("cpu")))


def check_reader(directory, device, bits):
    from comfy import memory_management as memory

    x = torch.randn((2048, 1024), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(832))
    q = mapped(packet(x.to(device), bits, 0), directory)
    buf = torch.empty(memory.vram_aligned_size([q, None]), device=device, dtype=torch.uint8)
    w, _ = memory.interpret_gathered_like([q, None], buf)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    if not memory.read_tensor_file_slice_into(q, w, stream=stream):
        raise RuntimeError("No packet file reader")
    if not torch.equal(w._qdata.cpu(), q._qdata):
        raise RuntimeError("Worker packet transfer failed")
    if not torch.equal(w.dequantize().cpu().view(torch.int16), x.view(torch.int16)):
        raise RuntimeError("Worker packet restoration failed")


def targets(model):
    if len(model.blocks) != 50:
        raise ValueError("Expected 50 H3 DiT blocks")
    for i, block in enumerate(model.blocks):
        for key, shape in SHAPES.items():
            layer = block.get_submodule(key)
            weight = layer.weight
            if (
                tuple(weight.shape) != shape
                or weight.device.type != "cpu"
                or weight.dtype != torch.bfloat16
                or hasattr(weight, "_qdata")
                or layer.bias is not None
                or hasattr(layer, "_v")
                or getattr(layer, "weight_function", ())
                or getattr(layer, "bias_function", ())
            ):
                raise ValueError(f"Unexpected H3 layout at block {i} {key}")
            yield layer


def choose(mode, free):
    if str(mode) not in ("auto", "0", "3", "4"):
        raise ValueError("Unknown packing mode")
    # Allow space for exponent escapes and output. The packets are transient.
    if str(mode) == "auto":
        return 3 if free >= 30 * 2**30 else 0
    return int(mode)


def validate_device(device):
    """Exercise encode, offsets, spills, and exact decoding before loading H3."""
    x = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).reshape(256, 256)
    for source in (
        x,
        torch.zeros_like(x),
        x.flatten()[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(413))].reshape_as(x),
    ):
        for bits in (3, 4):
            q = packet(source.to(device), bits, 0)
            _, cpu = cpu_packet(source, bits, base=q._params.base)
            if not torch.equal(q._qdata.cpu(), cpu):
                raise RuntimeError(f"Incorrect {bits}-bit exponent coding on {device}")


def install(patcher, bits, directory):
    """Use file-backed CPU packets and Comfy's existing dynamic VRAM prefetcher."""
    from comfy import model_management as mm

    if not bits:
        return {"mode": "original"}
    if (
        not patcher.is_dynamic()
        or patcher.loaded_size()
        or patcher.patches
        or patcher.backup
        or patcher.weight_wrapper_patches
    ):
        raise RuntimeError("Expected an unloaded, unmodified H3 dynamic model")
    layers = list(targets(patcher.model.diffusion_model))
    import resource

    cap = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if cap != resource.RLIM_INFINITY and cap < len(layers) + 80:
        raise ValueError("File limit too low for anonymous H3 packets. Increase it or use --packing 0.")
    original = sum(layer.weight.nbytes for layer in layers)
    if original != 38535168000:
        raise ValueError("Unexpected H3 weight size")
    minimum = sum(geometry(l.weight.numel(), bits)[1] for l in layers)
    if shutil.disk_usage(directory).free < minimum + 2**30:
        raise RuntimeError("Insufficient scratch for mapped packets. Use --packing 0 or another --scratch.")
    t = time.perf_counter()
    stored = spills = 0
    for i, layer in enumerate(layers):
        w = layer.weight.detach().to(patcher.load_device)
        q = packet(w, bits, i)
        if q._qdata.numel() >= w.nbytes:
            raise RuntimeError("Packet would expand the model")
        if shutil.disk_usage(directory).free < q._qdata.numel() + 2**30:
            raise RuntimeError("Not enough space for remaining H3 packets")
        new = mapped(q, directory)
        info = getattr(new._qdata.untyped_storage(), "_comfy_tensor_file_slice", None)
        if info is None or info.file_ref.closed:
            raise RuntimeError("Lost packet file handle")
        stored += new._qdata.numel() + new._params.scale.nbytes
        spills += new._params.spills
        layer.weight = torch.nn.Parameter(new, requires_grad=False)
        del new, q, w
        if (i + 1) % 20 == 0:
            print("Verified packed matrices", i + 1, flush=True)
    patcher.size = mm.module_size(patcher.model)
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        mode="lossless",
        bits=bits,
        verified=len(layers),
        original=original,
        packed=stored,
        escaped=spills,
        prepare_s=time.perf_counter() - t,
    )
