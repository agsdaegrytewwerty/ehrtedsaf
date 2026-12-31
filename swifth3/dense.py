"""Guarded SM120 attention and gate/value projection for checkpointed H3 inference."""
import ctypes as C
from contextlib import contextmanager
from functools import lru_cache, wraps
import os
from pathlib import Path

from .device import P, check, library


def compile_code(name):
    # Keep the tested rounding points in both kernels. Do not enable fast math.
    lib, prog = library(), P()
    if name not in ("h3_attention.cu", "paired.cu"):
        raise ValueError("unknown SM120 kernel")
    source = Path(__file__).with_name(name).read_bytes()
    check(lib.nvrtcCreateProgram(C.byref(prog), source, name.encode(), 0, None, None))
    try:
        options = (b"--gpu-architecture=sm_120", b"--std=c++17", b"--ptxas-options=-v", b"--restrict")
        params = (C.c_char_p * len(options))(*options)
        check(lib.nvrtcCompileProgram(prog, len(options), params))
        size = C.c_size_t()
        check(lib.nvrtcGetCUBINSize(prog, C.byref(size)))
        binary = C.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog, binary))
        if not binary.raw.startswith(b"\x7fELF"):
            raise ValueError("Expected SM120 CUDA binary")
        return binary.raw
    finally:
        check(lib.nvrtcDestroyProgram(C.byref(prog)))


@lru_cache(None)
def kernel(device, name):
    import torch
    if (torch.cuda.current_stream().device != device
            or torch.cuda.get_device_capability(device) != (12, 0)
            or "RTX 5090" not in torch.cuda.get_device_name(device)):
        raise ValueError("Unsupported SM120 device")
    source = {"skip4": "h3_attention.cu", "pair128": "paired.cu"}[name]
    driver, module, fn = C.CDLL("libcuda.so.1"), P(), P()
    check(driver.cuModuleLoadData(C.byref(module), compile_code(source)))
    try:
        check(driver.cuModuleGetFunction(C.byref(fn), module, name.encode()))
    except Exception:
        driver.cuModuleUnload(module)
        raise
    return driver, module, fn


def eligible(heads, kwargs):
    options = kwargs.get("transformer_options") or {}
    return (heads == 56 and kwargs.get("skip_reshape") is True
            and kwargs.get("mask") is None
            and kwargs.keys() <= {"mask", "skip_reshape", "preferred_attention", "transformer_options"}
            and "minimax_h3_layout" in options and "optimized_attention_override" not in options
            and getattr(kwargs.get("preferred_attention"), "function", None) is None)


def packed(q, k, v):
    import torch
    # Short inputs can select native SplitKV with a different reduction order.
    if (q.ndim != 4 or not 16384 <= q.shape[2] <= 92230 or not q.is_cuda
            or q.device != torch.cuda.current_stream().device
            or torch.cuda.is_current_stream_capturing()
            or not torch.backends.cuda.flash_sdp_enabled() or q.data_ptr() % 16):
        return None
    n = q.shape[2]
    base = q.untyped_storage().data_ptr()
    for i, t in enumerate((q, k, v)):
        if (type(t) is not torch.Tensor or t.requires_grad or t.dtype != torch.bfloat16
                or t.device != q.device or tuple(t.shape) != (1, 56, n, 128)
                or t.stride()[1:] != (128, 21504, 1)
                or t.untyped_storage().data_ptr() != base
                or t.storage_offset() != q.storage_offset() + i * 7168):
            return None
    return q.as_strided((n, 3, 56, 128), (21504, 7168, 128, 1))


def _forward(buf):
    import torch
    stream = torch.cuda.current_stream()
    if (not buf.is_cuda or buf.device != stream.device or not buf.is_contiguous()
            or buf.dtype != torch.bfloat16 or buf.requires_grad or buf.data_ptr() % 16
            or tuple(buf.shape[1:]) != (3, 56, 128) or not 16384 <= len(buf) <= 92230):
        raise ValueError("Invalid packed H3 attention input")
    driver, module, fn = kernel(buf.device, "skip4")
    out = torch.empty((1, len(buf), 7168), device=buf.device, dtype=buf.dtype)
    args = (P(buf.data_ptr()), P(out.data_ptr()), C.c_int(len(buf)), C.c_int(56))
    ptrs = (P * len(args))(*(C.addressof(arg) for arg in args))
    check(driver.cuLaunchKernel(fn, (len(buf) + 63) // 64, 56, 1, 128, 1, 1, 0,
                                P(stream.cuda_stream), ptrs, None))
    return out


@contextmanager
def dense_attention(current):
    """Check the entire first result per request and length against the installed backend."""
    import torch
    request = current.get()
    if (not request or not request.get("recovery")
            or os.getenv("PROJECTSWIFT_H3_RECOVERY_ATTN", "1") == "0"
            or torch.__version__ != "2.10.0+cu130"):
        yield
        return
    from comfy.ldm.minimax import model
    from comfy.ldm.modules import attention
    original = model.optimized_attention
    if original is not attention.attention_pytorch or getattr(original, "container_function", None):
        yield
        return
    box = attention.AttentionTensorContainer
    checked = set()
    disabled = False
    calls = 0

    @wraps(original)
    def dispatch(q, k, v, heads, **kwargs):
        nonlocal disabled, calls
        def native():
            return original(q, k, v, heads, **kwargs)

        if (disabled or current.get() is not request or not eligible(heads, kwargs)
                or not all(isinstance(item, box) for item in (q, k, v))):
            return native()
        buf = packed(q.peek(), k.peek(), v.peek())
        if buf is None:
            return native()
        key = (buf.device, len(buf))
        # The native call consumes the boxes. Keep its result as the fallback
        # so no validation failure can run any part of the sampler twice.
        ref = native() if key not in checked else None
        try:
            if ref is not None:
                from comfy.model_prefetch import pause_malloc_graph
                with pause_malloc_graph():
                    out = _forward(buf)
                    if (out.dtype != ref.dtype or out.shape != ref.shape
                            or not torch.equal(out.view(torch.int16), ref.view(torch.int16))):
                        raise ValueError("attention parity")
                checked.add(key)
            else:
                out = _forward(buf)
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError, C.ArgumentError) as exc:
            disabled = True
            print("H3 recovery using native attention", type(exc).__name__, flush=True)
            if ref is not None:
                return ref
        else:
            if ref is None:
                q.take()
                k.take()
                v.take()
            calls += 1
            return out
        return native()

    model.optimized_attention = dispatch
    try:
        yield
    finally:
        if model.optimized_attention is dispatch:
            model.optimized_attention = original
        print("H3 recovery SM120 attention calls", calls, "checks", len(checked),
              "disabled", disabled, flush=True)


def _paired(x, w):
    import torch
    stream = torch.cuda.current_stream()
    if (not x.is_cuda or x.device != stream.device or w.device != stream.device
            or not x.is_contiguous() or not w.is_contiguous()
            or x.dtype != torch.bfloat16 or w.dtype != x.dtype
            or x.requires_grad or w.requires_grad or x.data_ptr() % 16 or w.data_ptr() % 16
            or tuple(w.shape) != (28672, 5376) or tuple(x.shape[1:]) != (5376,)
            or not 16384 <= len(x) <= 92230):
        raise ValueError("Invalid paired H3 projection input")
    driver, module, fn = kernel(x.device, "pair128")
    out = torch.empty((len(x), 14336), device=x.device, dtype=x.dtype)
    args = (P(x.data_ptr()), P(w.data_ptr()), P(out.data_ptr()), C.c_int(len(x)))
    ptrs = (P * len(args))(*(C.addressof(arg) for arg in args))
    check(driver.cuLaunchKernel(fn, ((len(x) + 127) // 128) * 224, 1, 1, 256, 1, 1, 0,
                                P(stream.cuda_stream), ptrs, None))
    return out


def unmodified(linear, ops, out_features, in_features):
    from .packets import LAYOUT
    return (type(linear) in (ops.disable_weight_init.Linear, ops.manual_cast.Linear)
            and linear.bias is None
            and (linear.out_features, linear.in_features) == (out_features, in_features)
            and getattr(linear.weight, "_layout_cls", LAYOUT) == LAYOUT
            and not (linear.weight_function or linear.bias_function
                     or getattr(linear, "weight_lowvram_function", None)
                     or getattr(linear, "bias_lowvram_function", None)
                     or linear._forward_hooks or linear._forward_pre_hooks
                     or "forward" in vars(linear) or "forward_comfy_cast_weights" in vars(linear)))


def eligible_mlp(block, x):
    import torch
    from comfy import ops
    return (not torch.is_grad_enabled() and not torch.is_autocast_enabled()
            and type(x) is torch.Tensor and x.is_cuda and x.dtype == torch.bfloat16
            and x.ndim == 2 and x.shape[1] == 5376 and 16384 <= len(x) <= 92230
            and x.is_contiguous() and x.data_ptr() % 16 == 0
            and x.device == torch.cuda.current_stream().device
            and not torch.cuda.is_current_stream_capturing()
            and unmodified(block.fc1, ops, 28672, 5376)
            and unmodified(block.fc2, ops, 5376, 14336))


@contextmanager
def paired_projection(current):
    """Keep the original fc2 and the existing one-pass activation as fallback."""
    import torch
    request = current.get()
    if (not request or not request.get("recovery")
            or os.getenv("PROJECTSWIFT_H3_RECOVERY_PAIR", "1") == "0"
            or torch.__version__ != "2.10.0+cu130"):
        yield
        return

    from comfy import ops
    from comfy.ldm.minimax.model import MLP
    from comfy.model_prefetch import pause_malloc_graph
    from .fastpath import staged
    original = MLP.forward
    checked = set()
    disabled = False
    calls = 0

    @wraps(original)
    def forward(block, x):
        nonlocal disabled, calls
        if disabled or current.get() is not request or not eligible_mlp(block, x):
            return original(block, x)
        key = (x.device, len(x))
        # The normal projection consumes its full temporary before the candidate
        # allocates anything. Compare every BF16 bit on the first real input.
        ref = None
        try:
            with staged(block.fc1, x) as w:
                if key not in checked:
                    # Restore each weight only once, including during verification.
                    kernel(x.device, "pair128")
                    ref = ops.INPUT_ACT_EAGER["swiglu"](torch.nn.functional.linear(x, w))
                    with pause_malloc_graph():
                        out = _paired(x, w)
                        if (ref.shape != out.shape or out.dtype != ref.dtype
                                or not torch.equal(ref.view(torch.int16), out.view(torch.int16))):
                            raise ValueError("paired projection parity")
                    checked.add(key)
                else:
                    out = _paired(x, w)
            del w
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError, C.ArgumentError) as exc:
            disabled = True
            print("H3 recovery using original projection", type(exc).__name__, flush=True)
        else:
            calls += 1
            del ref
            return block.fc2(out)
        # Execute the down projection just once. Errors here belong to Comfy.
        return block.fc2(ref) if ref is not None else original(block, x)

    MLP.forward = forward
    try:
        yield
    finally:
        if MLP.forward is forward:
            MLP.forward = original
        print("H3 recovery paired projection calls", calls, "checks", len(checked),
              "disabled", disabled, flush=True)
