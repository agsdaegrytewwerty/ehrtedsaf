"""Keep the ticket-owning H3 sampler, including its original update and resume logic."""
from contextlib import contextmanager, nullcontext
from functools import lru_cache, wraps
import os


@lru_cache(None)
def checked_activation(device, original):
    import torch
    from .fastpath import activation, equal
    # Check every finite BF16 gate with a multiplier of one, including signed zero.
    a = torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.bfloat16)
    a = torch.where(torch.isfinite(a), a, 0.)
    x = torch.stack((a.view(64, -1), torch.ones_like(a).view(64, -1)), 1).flatten(1)
    if equal(original(x), activation(x, True)):
        return activation
    return None


@contextmanager
def fused_ffn(current):
    import torch
    from comfy import ops

    table = getattr(ops, "INPUT_ACT_EAGER", {})
    original = table.get("swiglu")
    if not original:
        yield
        return
    request = current.get()
    checked = False
    fused = None
    calls = 0

    def swiglu(x):
        nonlocal checked, fused, calls
        if (current.get() is not request or x.ndim != 2 or x.size(1) != 28672
                or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            return original(x)
        try:
            if not checked:
                checked = True
                from comfy.model_prefetch import pause_malloc_graph
                from .fastpath import equal
                with pause_malloc_graph():
                    fn = checked_activation(x.device, original)
                    if fn and equal(original(x[:32]), fn(x[:32], True)):
                        fused = fn
            if fused:
                result = fused(x, True)
                calls += 1
                return result
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            fused = None
            print("H3 recovery using eager SwiGLU", type(exc).__name__, flush=True)
        return original(x)

    table["swiglu"] = swiglu
    try:
        yield
    finally:
        if table.get("swiglu") is swiglu:
            table["swiglu"] = original
        print("H3 recovery fused SwiGLU calls", calls, flush=True)


class RecoveryNorm:
    """One ticket's row maps and parity checks. Never retain live activations."""

    def __init__(self):
        self.maps = {}
        self.checked = set()
        self.disabled = False
        self.calls = 0
        self.native = 0

    @staticmethod
    def eligible(layer, x, shift, scale, segments):
        import torch
        from comfy import ops

        return (
            type(layer) in (ops.disable_weight_init.RMSNorm, ops.manual_cast.RMSNorm)
            and layer.eps == 1e-5 and tuple(layer.normalized_shape) == (5376,)
            and layer.weight is not None and layer.bias is None
            and not (layer.weight_function or layer.bias_function
                     or getattr(layer, "weight_lowvram_function", None)
                     or getattr(layer, "bias_lowvram_function", None)
                     or layer._forward_hooks or layer._forward_pre_hooks
                     or "forward" in vars(layer) or "forward_comfy_cast_weights" in vars(layer))
            and not torch.is_grad_enabled() and not torch.is_autocast_enabled()
            and x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and x.shape[1] == 5376 and 0 < x.numel() < 2**31
            and x.is_contiguous() and x.data_ptr() % 8 == 0
            and shift.device == scale.device == x.device and shift.shape == scale.shape
            and shift.dtype == scale.dtype and scale.dtype in (torch.float32, torch.bfloat16)
            and scale.ndim == 2 and 0 < len(scale) <= 12 and scale.shape[1] == 5376
            and 0 < len(segments) <= 64
            and all(type(a) is type(b) is type(i) is int for a, b, i in segments)
        )

    @staticmethod
    def matches(x, weight, shift, scale, segments, out, eps):
        # Compare the actual kernel result, including the first and last rows
        # of every modality. Keep reference memory independent of clip size.
        from torch.nn import functional as F
        from comfy.ldm.minimax.model import _mod_scale_shift
        from .fastpath import equal
        import torch

        parts, short, end = [], [], 0
        for a, b, i in segments:
            if a == b:
                continue
            size = min(32, b - a)
            parts.append(slice(a, a + size))
            if a + size < b:
                parts.append(slice(b - 1, b))
                size += 1
            short.append((end, end + size, i))
            end += size
        sample = torch.cat([x[s] for s in parts])
        ref = F.rms_norm(sample, (5376,), weight, eps)
        _mod_scale_shift(ref, shift, scale, short)
        return equal(ref, torch.cat([out[s] for s in parts]))

    def run(self, layer, x, shift, scale, segments):
        import torch
        from comfy import ops
        from comfy.model_prefetch import pause_malloc_graph
        from .fastpath import kernels, row_ids

        layout = (tuple(segments), len(x), len(scale), x.device)
        if layout not in self.maps:
            with pause_malloc_graph():
                self.maps[layout] = row_ids(segments, len(x), len(scale), x.device)
        # A dynamic Comfy module may expose a CPU parameter even when the
        # current, prefetched weight is already resident on the device.
        ops.run_every_op()
        cast = (ops.CastBiasWeightContext(layer, x, offloadable=True)
                if layer.comfy_cast_weights else nullcontext((layer.weight, None)))
        with cast as (w, bias):
            if (bias is not None or w.device != x.device or w.dtype != x.dtype
                    or tuple(w.shape) != (5376,) or not w.is_contiguous()
                    or w.data_ptr() % 8 or hasattr(w, "_qdata")):
                return None
            out = torch.empty_like(x)
            mul = (1.0 + scale.to(x.dtype)).contiguous()
            add = shift.to(x.dtype).contiguous()
            kernels(x.device).launch("norm_mod", (len(x), 1), x, w, mul, add,
                                     self.maps[layout], out, 5376, layer.eps, 3)
            key = (layer, layout, scale.dtype)
            if key not in self.checked:
                with pause_malloc_graph():
                    if not self.matches(x, w, shift, scale, segments, out, layer.eps):
                        raise ValueError("RMSNorm parity")
                self.checked.add(key)
            self.calls += 1
            return out

    def norm(self, layer, x, shift, scale, segments):
        from comfy.ldm.minimax.model import _mod_scale_shift

        try:
            if not self.disabled and self.eligible(layer, x, shift, scale, segments):
                out = self.run(layer, x, shift, scale, segments)
                if out is not None:
                    return out
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            # No in-place writes to x, and never re-enter the ticket owner.
            self.disabled = True
            print("H3 recovery using native RMSNorm", type(exc).__name__, flush=True)
        self.native += 1
        return _mod_scale_shift(layer(x), shift, scale, segments)


@contextmanager
def fused_norm(current):
    """Use only mode 3 on the validated worker. Skip tuning and sampler replacement."""
    import torch
    request = current.get()
    if (not request or not request.get("recovery")
            or os.getenv("PROJECTSWIFT_H3_RECOVERY_NORM", "1") == "0"
            or torch.__version__ != "2.10.0+cu130"):
        yield
        return
    from comfy.ldm.minimax.model import DiTBlock
    from .fastpath import Combined

    dispatch = RecoveryNorm()
    original = DiTBlock.forward

    @wraps(original)
    def forward(block, *args, **kwargs):
        if current.get() is not request or dispatch.disabled:
            return original(block, *args, **kwargs)
        # Only use the pinned DiT forward order. Attention, residual, MLP
        # and prefetch still use their own native dispatch.
        return Combined.block(dispatch, block, *args, **kwargs)

    DiTBlock.forward = forward
    try:
        yield
    finally:
        if DiTBlock.forward is forward:
            DiTBlock.forward = original
        print("H3 recovery fused RMSNorm calls", dispatch.calls,
              "checks", len(dispatch.checked), "native", dispatch.native,
              "disabled", dispatch.disabled, flush=True)
        dispatch.maps.clear()
        dispatch.checked.clear()
