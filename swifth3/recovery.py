"""Keep the ticket-owning H3 sampler, including its original update and resume logic."""
from contextlib import contextmanager
from functools import lru_cache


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
