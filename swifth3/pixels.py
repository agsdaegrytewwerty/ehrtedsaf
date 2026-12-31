"""Compact H3 output using the model's own temporal writer and original tile grid."""

from contextlib import contextmanager, ExitStack
from unittest.mock import patch

import torch


class Blends:
    """Cache the pinned model's spatial ramps and write only the fresh tile seam."""

    def __init__(self, original):
        self.original = original
        self.ramps = {}
        self.count = 0

    def __call__(self, a, b, blend_extent, dim):
        n = min(a.shape[dim], b.shape[dim], blend_extent)
        if dim not in (-1, -2) or n <= 0 or a.dtype != b.dtype or a.device != b.device:
            return self.original(a, b, blend_extent, dim)
        key = (n, b.ndim, b.device, b.dtype, dim)
        if key not in self.ramps:
            shape = [1] * b.ndim
            shape[dim] = n
            pos = torch.arange(n, device=b.device, dtype=b.dtype)
            self.ramps[key] = ((1 - pos / n).view(shape), (pos / n).view(shape))
        left, right = self.ramps[key]
        prev = a.narrow(dim, a.size(dim) - n, n)
        edge = b.narrow(dim, 0, n)
        # Preserve the two products and addition, including their rounding.
        edge.copy_(prev * left + edge * right)
        self.count += 1
        return b


def rgb8(final):
    # _finalize_pixels has already applied clamp(0, 1) in float32.
    if final.dtype != torch.float32 or final.ndim != 5 or final.shape[:2] != (1, 3):
        raise ValueError("Unexpected H3 pixel format")
    return final.mul_(255.0).to(dtype=torch.uint8, memory_format=torch.channels_last_3d)


def decode_owned(model, z, stats, pipe=None, saved=None):
    """Compact only finalized chunks. The next temporal overlap stays unmodified."""
    shape = model.decode_output_shape(z.shape)
    if shape[0] != 1 or shape[1] != 3 or z.size(2) <= 1:
        raise ValueError("Expected one H3 clip")
    buffer = torch.empty(shape, dtype=torch.uint8, device="cpu", memory_format=torch.channels_last_3d)
    checks = []
    finalize = model._finalize_pixels
    blend = Blends(model.blend)

    def pack(part):
        pixels = finalize(part)
        checks.append(torch.isfinite(pixels).all())
        return rgb8(pixels)

    from .tiles import RowTuner, Writer

    output = Writer(buffer, pipe) if pipe is not None else buffer
    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "_finalize_pixels", pack))
        if not stats.get("native_tiles"):
            tuner = RowTuner(model, stats, saved or {})
            stack.enter_context(patch.object(model, "blend", blend))
            stack.enter_context(patch.object(model, "_decode_tile_row", tuner.row))
        out = model.decode(z, output_buffer=output)
    if out is not output or not checks or not torch.stack(checks).all():
        raise RuntimeError("Missing, invalid or nonfinite H3 video")
    stats.update(rgb_chunks=len(checks), rgb_bytes=buffer.nbytes, seams=blend.count, ramps=len(blend.ramps))
    return buffer


@contextmanager
def compact_decode(vae, stats, pipe=None, saved=None):
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    model = vae.first_stage_model
    if (
        not isinstance(model, MiniMaxH3VideoVAE)
        or not vae.handles_tiling
        or vae.vae_output_dtype() != torch.float32
    ):
        raise ValueError("Expected the Swift H3 tiled VAE and FP32 output")

    def owned(samples, **kwargs):
        # At the pinned revision MiniMaxH3VideoVAE.decode_tiled calls decode
        # with its internal tiling and ignores the generic fallback tile sizes.
        return decode_owned(model, samples.to(vae.vae_dtype).to(vae.device), stats, pipe, saved)

    with patch.object(vae, "_decode_tiled_owned", owned):
        yield
