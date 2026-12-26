"""Process-local H3 kernels and shape selection, scoped to one sampler."""

import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .device import kernels
from .packets import LAYOUT, SHAPES, track
from .scheduling import Ahead, BlockRace, head_windows


def equal(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def timed(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    result = fn()
    b.record()
    b.synchronize()
    return result, a.elapsed_time(b)


def reuse_or_screen(candidates, cached, clock=timed):
    # A saved name is a hint. Recheck byte parity on the new input.
    if cached in candidates:
        ref = candidates["base"]()
        ok = cached == "base"
        if not ok:
            try:
                ok = equal(ref, candidates[cached]())
            except (RuntimeError, ValueError, NotImplementedError):
                ok = False
        del ref
        if ok:
            return dict(
                selected=cached, reused=True, choices={n: {"exact": True} for n in ("base", cached)}
            )
    return screen(candidates, clock)


def screen(candidates, clock=timed):
    """Warm once, then two balanced passes. Include layout copies in timings."""
    ref = candidates["base"]()
    stats = {"base": dict(exact=True, ms=[])}
    for name, fn in candidates.items():
        if name == "base":
            continue
        try:
            test = fn()
            stats[name] = dict(exact=equal(ref, test), ms=[])
            del test
        except torch.cuda.OutOfMemoryError:
            stats[name] = dict(exact=False, unavailable="Insufficient VRAM during screening")
        except (ValueError, RuntimeError, NotImplementedError) as e:
            stats[name] = dict(exact=False, unavailable=str(e)[:220])
    active = [name for name, d in stats.items() if d["exact"]]
    if len(active) == 1:
        return dict(selected="base", choices=stats)
    for order in (active, active[::-1]):
        for name in order:
            if not stats[name]["exact"]:
                continue
            result, ms = clock(candidates[name])
            stats[name]["ms"].append(ms)
            if not equal(ref, result):
                if name == "base":
                    raise RuntimeError("Reference kernel is not repeatable")
                stats[name]["exact"] = False
            del result
    valid = {k: median(v["ms"]) for k, v in stats.items() if v["exact"]}
    win = min(valid, key=valid.get)
    if valid[win] >= 0.985 * valid["base"]:
        win = "base"
    return dict(selected=win, median_ms=valid, choices=stats)


def activation(a, fused):
    if not fused:
        gate, up = a.chunk(2, dim=1)
        return F.silu(gate).mul_(up)
    rows, wide = a.shape
    if wide % 2 or not a.is_contiguous() or a.dtype != torch.bfloat16:
        raise ValueError("Unsupported SwiGLU tensor")
    w = wide // 2
    out = torch.empty((rows, w), device=a.device, dtype=a.dtype)
    for x, y in zip(a.split(32768), out.split(32768), strict=True):
        kernels(a.device).launch("swiglu", ((w + 255) // 256, len(x)), x, y, w)
    return out


def feed(x, w1, w2, rows, fused):
    if not rows:
        return F.linear(activation(F.linear(x, w1), fused), w2)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    # Both weights are staged once, then reused for all row tiles.
    for src, dst in zip(x.split(rows), out.split(rows), strict=True):
        h = activation(F.linear(src, w1), fused)
        torch.mm(h, w2.t(), out=dst)
        del h
    return out


def row_ids(segments, n, count, device):
    ids = torch.empty(n, dtype=torch.int32, device="cpu")
    end = 0
    for a, b, row in segments:
        if a != end or not a <= b <= n or type(row) != int or not 0 <= row < count:
            raise ValueError("Unexpected modulation layout")
        ids[a:b].fill_(row)
        end = b
    if end != n:
        raise ValueError("Incomplete modulation layout")
    return ids.to(device)


def modulate(x, shift, scale, ids):
    mul = (1.0 + scale.to(x.dtype)).contiguous()
    add = shift.to(x.dtype).contiguous()
    kernels(x.device).launch("modulate", (len(x), 1), x, mul, add, ids, x.shape[1])
    return x


def residual(x, gate, other, ids):
    kernels(x.device).launch(
        "residual", (len(x), 1), x, other, gate.to(x.dtype).contiguous(), ids, x.shape[1]
    )
    return x


@contextmanager
def staged(layer, x):
    from comfy import ops

    if (
        x.dtype != torch.bfloat16
        or layer.bias is not None
        or getattr(layer, "weight_function", ())
        or getattr(layer, "bias_function", ())
        or getattr(layer, "weight_lowvram_function", None)
    ):
        raise ValueError("Unmodified BF16 H3 projections required")
    ops.run_every_op()
    with ops.CastBiasWeightContext(layer, x, offloadable=True, compute_dtype=x.dtype) as (w, bias):
        if bias is not None:
            raise ValueError("Unexpected H3 bias")
        if getattr(w, "_layout_cls", None) == LAYOUT:
            w = w.dequantize()
        if (
            w.dtype != x.dtype
            or w.device != x.device
            or hasattr(w, "_qdata")
            or tuple(w.shape) != (layer.out_features, layer.in_features)
        ):
            raise ValueError("Incorrect staged tensor")
        yield w


def projection(ahead, layer, x):
    with ahead.take(layer, x, staged) as w:
        return F.linear(x, w)


def sdpa(backend, q, k, v, pack=""):
    def compact(x):
        return x.transpose(1, 2).contiguous().transpose(1, 2)

    if pack == "heads":
        q, k, v = (t.contiguous() for t in (q, k, v))
    elif pack:
        if pack == "qkv":
            q = compact(q)
        k, v = compact(k), compact(v)
    with sdpa_kernel(backend):
        out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(1, q.size(2), -1)


def grouped_heads(backend, q, k, v, heads_per_group):
    # Re-express independent heads as a batch without splitting the key sequence.
    # These input views share the QKV allocation.
    _, heads, length, dim = q.shape

    def group(t):
        return t[0].unflatten(0, (heads // heads_per_group, heads_per_group))

    with sdpa_kernel(backend):
        out = F.scaled_dot_product_attention(group(q), group(k), group(v))
    return out.permute(2, 0, 1, 3).reshape(1, length, heads * dim)


def chunk_attention(backend, q, k, v, rows):
    # Every query tile still sees the full key/value sequence.
    out = torch.empty((1, q.size(2), q.size(1) * q.size(3)), device=q.device, dtype=q.dtype)
    for src, dst in zip(q.split(rows, dim=2), out.split(rows, dim=1), strict=True):
        dst.copy_(sdpa(backend, src, k, v))
    return out


def cute(fn, q, k, v):
    try:
        value = fn(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            causal=False,
            softmax_scale=None,
            num_splits=1,
        )
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as e:
        raise ValueError(str(e)) from e
    if isinstance(value, tuple):
        value = value[0]
    return value.flatten(2)


class Combined:
    def __init__(self, model, packed=False, tune=True, fixture=False, saved=None):
        self.saved = saved or {}
        self.overlap = False
        self.ahead = Ahead()
        self.race = BlockRace(self)
        self.model, self.packed, self.tune, self.fixture = model, packed, tune, fixture
        if not fixture and len(model.blocks) != 50:
            raise ValueError("Expected 50 transformer blocks")
        self.plans = {}
        self.fa4 = None
        self.hits = Counter()
        self.notes = []
        if tune and not fixture:
            try:
                from flash_attn.cute import flash_attn_func

                self.fa4 = flash_attn_func
            except Exception as e:
                self.notes.append("Optional FA4 unavailable " + type(e).__name__)

    def select(self, key, choices):
        if key not in self.plans:
            from comfy.model_prefetch import pause_malloc_graph

            t = time.perf_counter()
            if self.tune:
                with pause_malloc_graph():
                    plan = reuse_or_screen(choices, self.saved.get(key))
            else:
                plan = dict(selected="base")
            plan["screen_s"] = time.perf_counter() - t
            self.plans[key] = plan
            print("H3 kernel", key, plan["selected"], plan.get("median_ms", {}), flush=True)
        return self.plans[key]["selected"]

    def attempt(self, key, probe):
        if key not in self.plans:
            from comfy.model_prefetch import pause_malloc_graph

            with pause_malloc_graph():
                t = time.perf_counter()
                self.plans[key] = dict(
                    selected="fused" if probe() else "base", screen_s=time.perf_counter() - t
                )
        return self.plans[key]["selected"] == "fused"

    def attn(self, original, q, k, v, heads, **kw):
        from comfy.ldm.modules.attention import AttentionTensorContainer as Box

        if (
            not isinstance(q, Box)
            or not kw.get("skip_reshape")
            or kw.get("mask") is not None
            or "minimax_h3_layout" not in (kw.get("transformer_options") or {})
            or (kw.get("transformer_options") or {}).get("optimized_attention_override")
            or getattr(kw.get("preferred_attention"), "function", None) is not None
        ):
            return original(q, k, v, heads, **kw)
        x = q.peek()
        if x.shape[2] < 1024 or heads != 56 or x.dtype != torch.bfloat16 or not x.is_cuda:
            return original(q, k, v, heads, **kw)
        q, k, v = (w.take() for w in (q, k, v))
        if q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128 or q.shape[0] != 1:
            raise ValueError("Unexpected H3 attention shape")

        def base():
            return original(Box(q), Box(k), Box(v), heads, **kw)

        if self.overlap:
            block = self.race.block
            self.hits["overlapped_restores"] += self.ahead.enqueue(
                (block.attn.out_proj, block.mlp.fc1, block.mlp.fc2), q, staged
            )
        choices = {"base": base}
        flash = SDPBackend.FLASH_ATTENTION
        # Compare sequential windows against the single-launch batch reshapes.
        # Two full-length K/V tensors per head, measured in bytes.
        per_head = 2 * k.size(2) * k.size(3) * k.element_size()
        l2 = getattr(torch.cuda.get_device_properties(q.device), "L2_cache_size", 0) or 96 * 2**20
        groups = {1, 2, max(1, min(8, l2 // per_head))}
        for group in sorted(groups):
            choices[f"window_{group}"] = partial(head_windows, flash, q, k, v, group)
        for label, backend in (
            ("flash", flash),
            ("cudnn", SDPBackend.CUDNN_ATTENTION),
            ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ):
            choices[label] = partial(sdpa, backend, q, k, v)
        for layout in ("kv", "qkv", "heads"):
            choices["compact_" + layout] = partial(sdpa, flash, q, k, v, layout)
        for group in (8, 1):
            choices[f"flash_group_{group}"] = partial(grouped_heads, flash, q, k, v, group)
        if q.shape[2] > 32768:
            choices["flash_query_16k"] = partial(chunk_attention, flash, q, k, v, 16384)
        if self.fa4:
            choices["flash4"] = partial(cute, self.fa4, q, k, v)
        key = f"attention/{q.shape[2]}/{q.stride(2)}"
        pick = self.select(key, choices)
        self.hits["attention/" + pick] += 1
        return choices[pick]()

    def mlp(self, module, x):
        if x.ndim != 2 or not x.is_contiguous():
            raise ValueError("Expected contiguous H3 feed-forward input")
        with self.ahead.take(module.fc1, x, staged) as w1, self.ahead.take(module.fc2, x, staged) as w2:
            fused = self.plans.get("swiglu", {}).get("selected") == "fused"
            choices = {"base": partial(feed, x, w1, w2, 0, fused)}
            for rows in (8192, 16384, 32768):
                if rows < len(x):
                    choices[str(rows)] = partial(feed, x, w1, w2, rows, fused)
            key = f"mlp/{len(x)}"
            self.ffn_key = key
            pick = self.select(key, choices)
            if self.race.choice:
                pick = self.race.choice.split("/")[0]
            self.hits["mlp/" + pick] += 1
            if fused:
                self.hits["swiglu"] += 1
            return choices[pick]()

    def ids(self, x, table, segments):
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not x.is_contiguous()
            or x.numel() >= 2**31
            or table.ndim != 2
            or table.shape[1] != x.shape[1]
            or table.device != x.device
            or any(type(k) != int for _, _, k in segments)
        ):
            return None
        key = (tuple(segments), len(x), len(table), x.device)
        if key not in self.maps:
            from comfy.model_prefetch import pause_malloc_graph

            with pause_malloc_graph():
                self.maps[key] = row_ids(segments, len(x), len(table), x.device)
        return self.maps[key]

    def mod(self, original, h, shift, scale, segments):
        ids = self.ids(h, scale, segments)
        if (
            ids is not None
            and shift.shape == scale.shape
            and self.attempt(
                "modulate",
                lambda: equal(
                    original(h.clone(), shift, scale, segments), modulate(h.clone(), shift, scale, ids)
                ),
            )
        ):
            self.hits["modulation"] += 1
            return modulate(h, shift, scale, ids)
        self.hits["modulation_base"] += 1
        return original(h, shift, scale, segments)

    def gate(self, original, x, gate, other, segments):
        ids = self.ids(x, gate, segments)
        if (
            ids is not None
            and other.shape == x.shape
            and other.dtype == x.dtype
            and other.is_contiguous()
            and self.attempt(
                "residual",
                lambda: equal(
                    original(x.clone(), gate, other, segments), residual(x.clone(), gate, other, ids)
                ),
            )
        ):
            self.hits["residual"] += 1
            return residual(x, gate, other, ids)
        self.hits["residual_base"] += 1
        return original(x, gate, other, segments)

    def norm(self, layer, x, shift, scale, segments):
        import comfy.ldm.minimax.model as m

        def base():
            return m._mod_scale_shift(layer(x), shift, scale, segments)

        ids = self.ids(x, scale, segments)
        w = layer.weight
        if (
            ids is None
            or w is None
            or w.device != x.device
            or w.dtype != x.dtype
            or x.shape[1] != 5376
            or tuple(w.shape) != (5376,)
            or not w.is_contiguous()
            or shift.shape != scale.shape
            or shift.device != x.device
            or layer.eps is None
            or getattr(layer, "weight_function", ())
            or getattr(layer, "weight_lowvram_function", None)
        ):
            self.hits["norm_original"] += 1
            return base()

        def fused(value, index, mode):
            out = torch.empty_like(value)
            mul = (1.0 + scale.to(value.dtype)).contiguous()
            add = shift.to(value.dtype).contiguous()
            kernels(x.device).launch(
                "norm_mod",
                (len(value), 1),
                value,
                w,
                mul,
                add,
                index,
                out,
                value.size(1),
                float(layer.eps),
                mode,
            )
            return out

        key = f"rms/{len(x)}/{layer.eps}"
        if key not in self.plans:
            from comfy.model_prefetch import pause_malloc_graph

            # Avoid eight full scans for reduction orders that already differ on a few rows.
            choices = {"base": base}
            with pause_malloc_graph():
                small = x[: min(len(x), 512)]
                index = ids[: len(small)]
                ref = layer(small)
                ref.mul_(1 + scale.to(x.dtype)[index.long()]).add_(shift.to(x.dtype)[index.long()])
                for mode in range(8):
                    if equal(ref, fused(small, index, mode)):
                        choices[str(mode)] = partial(fused, x, ids, mode)
                del ref
            self.select(key, choices)
        name = self.plans[key]["selected"]
        self.hits["rms/" + name] += 1
        return base() if name == "base" else fused(x, ids, int(name))

    def block(self, block, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        import comfy.ldm.minimax.model as m

        # Preserve DiTBlock's call order, including both adaptive projections and residuals.
        attention = block.attn if attention is None else attention
        sa, ma, ga, sf, mf, gf = block.adaln_proj(t_emb)
        h = self.norm(block.norm1, x, sa, ma, mod_segments)
        branch = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options or {})
        x = m._mod_gate(x, ga, branch, mod_segments)
        del branch, h
        h = self.norm(block.norm2, x, sf, mf, mod_segments)
        return m._mod_gate(x, gf, block.mlp(h), mod_segments)

    def embed(self, original, video, audio, context, layout, payload, transformer_options):
        import comfy.ldm.minimax.model as m

        # Swift first-frame inputs have one contiguous condition prefix.
        # Construct exactly the original projection rows without two boolean
        # scatters, a mask inversion or GPU copies of the CPU masks each step.
        kinds = tuple(k for _, _, k in layout.segments)
        if (
            kinds != ("text", "cond", "audio", "video")
            or context.shape[-1] != self.model.hidden_size
            or len(payload.get("cond_video_latents", ())) != 1
            or payload.get("cond_audio_latents")
        ):
            return original(video, audio, context, layout, payload, transformer_options)
        lengths = [b - a for a, b, _ in layout.segments]
        anchor = self.model._cond_video_rows(payload, video.device)
        v = m.patchify_video(video.float(), self.model.patch_size)
        a = m.pack_audio(audio.float())
        if [context.shape[1], len(anchor), len(a), len(v)] != lengths:
            raise ValueError("First-frame H3 row count changed")
        v_emb = self.model.video_patch_proj(torch.cat((anchor, v))).to(context.dtype)
        a_emb = self.model.audio_patch_proj(a).to(context.dtype)
        self.hits["first_frame_layout"] += 1
        return torch.cat((context[0], v_emb[: len(anchor)], a_emb, v_emb[len(anchor) :]))

    def validate_device(self, device):
        # Check every finite BF16 input to SiLU, including subnormals and signed zero.
        if self.fixture:
            return
        kernels(device)
        raw = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
        a = raw.view(torch.bfloat16)
        a = torch.where(torch.isfinite(a), a, 0.0)
        x = torch.stack((a.view(64, -1), torch.ones_like(a).view(64, -1)), 1).flatten(1)
        self.attempt("swiglu", lambda: equal(activation(x, False), activation(x, True)))

    @contextmanager
    def use(self):
        import comfy.ldm.minimax.model as m
        from comfy.model_prefetch import pause_malloc_graph

        self.hits.clear()
        self.maps = {}
        cache = {}
        freq = self.model.rope_freqs
        rotate = m.rope_rotation_table
        cond = self.model._cond_video_rows

        def frequencies(pos, device):
            if cache.get("position") is pos and cache["device"] == device:
                self.hits["freq_reuse"] += 1
                return cache["freq"]
            with pause_malloc_graph():
                result = freq(pos, device)
            cache.update(position=pos, device=device, freq=result)
            return result

        def rotation(ang, dtype):
            if cache.get("angle") is ang and cache["dtype"] == dtype:
                self.hits["rope_reuse"] += 1
                return cache["table"]
            with pause_malloc_graph():
                result = rotate(ang, dtype)
            cache.update(angle=ang, dtype=dtype, table=result)
            return result

        def anchor(payload, device):
            latents = tuple(payload.get("cond_video_latents", []))
            key = (
                int(payload.get("seed", 0)),
                payload.get("visual_cond_noise_aug", m.VISUAL_COND_TIMESTEP),
                device,
            )
            if (
                key == cache.get("key")
                and len(latents) == len(cache["latents"])
                and all(a is b for a, b in zip(latents, cache["latents"], strict=True))
            ):
                self.hits["anchor_reuse"] += 1
                return cache["anchor"]
            with pause_malloc_graph():
                result = cond(payload, device)
            cache.update(key=key, latents=latents, anchor=result)
            return result

        with ExitStack() as stack:

            def replace(o, k, v):
                stack.enter_context(patch.object(o, k, v))

            replace(self.model, "rope_freqs", frequencies)
            replace(m, "rope_rotation_table", rotation)
            replace(self.model, "_cond_video_rows", anchor)
            if hasattr(self.model, "_embed_and_pack"):
                replace(self.model, "_embed_and_pack", partial(self.embed, self.model._embed_and_pack))
            replace(m, "_mod_scale_shift", partial(self.mod, m._mod_scale_shift))
            replace(m, "_mod_gate", partial(self.gate, m._mod_gate))
            replace(m, "optimized_attention", partial(self.attn, m.optimized_attention))
            for block in self.model.blocks:
                replace(block, "forward", partial(self.block, block))
                replace(block.mlp, "forward", partial(self.mlp, block.mlp))
                if not self.fixture and self.tune:
                    stack.callback(block.register_forward_pre_hook(self.race.begin).remove)
                    stack.callback(block.register_forward_hook(self.race.end).remove)
                if self.packed:
                    for name in SHAPES:
                        layer = block.get_submodule(name)
                        if getattr(layer.weight, "_layout_cls", None) != LAYOUT:
                            raise RuntimeError("Lost packed weight")
                        if name.startswith("attn."):
                            replace(layer, "forward", partial(projection, self.ahead, layer))
            with track() as counts:
                try:
                    yield
                finally:
                    self.ahead.drain()
                    self.maps.clear()
                    cache.clear()
        if not self.fixture:
            if sum(n for k, n in self.hits.items() if k.startswith("mlp/")) != 400:
                raise RuntimeError("Unexpected feed-forward dispatch count")
            if sum(n for k, n in self.hits.items() if k.startswith("attention/")) != 400:
                raise RuntimeError("Expected 400 main H3 attention calls, check model and overrides")
            if self.packed:
                if counts != [8] * 200:
                    raise RuntimeError(f"Packed projection coverage {Counter(counts)}")
                self.hits["matrix_restores"] = sum(counts)
