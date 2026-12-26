"""Use live H3 block spans to decide how much memory to spend on FFN and unpacking."""

from contextlib import ExitStack, contextmanager
from statistics import median

import torch


def head_windows(backend, q, k, v, group):
    """Issue separate SDPA calls. Only one group's complete K/V set is active at a time."""
    from torch.nn.attention import sdpa_kernel

    if group < 1 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Expected joint self-attention")
    b, h, s, d = q.shape
    out = torch.empty((b, s, h, d), device=q.device, dtype=q.dtype)
    with sdpa_kernel(backend):
        for start in range(0, h, group):
            sl = slice(start, start + group)
            value = torch.nn.functional.scaled_dot_product_attention(q[:, sl], k[:, sl], v[:, sl])
            out[:, :, sl].copy_(value.transpose(1, 2))
            del value
    return out.flatten(2)


def race_plan(names):
    # Start and end at a completed block. The next transfer wait belongs to the next interval.
    if not 1 <= len(names) <= 8:
        raise ValueError("Unsupported block tuning set")
    n = 40 // (2 * len(names))
    return [name for name in [*names, *reversed(names)] for _ in range(n)]


def choose_window(seq, samples, initial):
    data = {}
    for option, (ms, missing, requested) in zip(seq, samples, strict=True):
        row = data.setdefault(option, dict(ms=[], unknown=0, requested_bytes=0))
        row["ms"].append(ms)
        row["unknown"] += missing
        row["requested_bytes"] += requested
    for stat in data.values():
        stat["median_ms"] = median(stat["ms"])
        stat["mean_ms"] = sum(stat["ms"]) / len(stat["ms"])
    # Whole spans count stalls. Require improvement in both the mean and the median.
    fastest = min(data, key=lambda k: data[k]["mean_ms"])
    if any(data[fastest][k] >= data[initial][k] * 0.985 for k in ("mean_ms", "median_ms")):
        fastest = initial
    return dict(selected=fastest, choices=data, initial=initial, measured_blocks=len(seq))


class BlockRace:
    """Use the first denoising step, without repeating a layer or changing any inputs."""

    def __init__(self, fast):
        self.fast = fast
        self.seq = []
        self.events = []
        self.traffic = []
        self.enabled = False
        self.choice = None
        self.pos = -1
        self.done = False

    def begin(self, block, inputs):
        self.block = block
        self.pos += 1
        if self.done or not self.fast.tune or self.pos < 4:
            return
        if self.pos == 4:
            key = self.fast.ffn_key
            plan = self.fast.plans[key]
            names = [k for k, v in plan["choices"].items() if v["exact"]]
            self.key = "blocks/" + key
            self.initial = plan["selected"] + "/serial"
            self.enabled = self.fast.packed and all(
                getattr(l, "_prefetch", None) is not None
                for l in (block.mlp.fc1, block.mlp.fc2, block.attn.out_proj)
            )
            names = [
                n + "/" + mode
                for n in names
                for mode in (("serial", "async") if self.enabled else ("serial",))
            ]
            cached = self.fast.saved.get(self.key)
            if cached in names and plan.get("reused"):
                self.fast.plans[self.key] = dict(selected=cached, reused=True)
                self.finish(cached)
                return
            if len(names) == 1:
                self.fast.plans[self.key] = dict(selected=self.initial)
                self.finish(self.initial)
                return
            self.seq = race_plan(names)
            self.events.append(self.last)
        self.choice = self.seq[self.pos - 4]
        self.fast.overlap = self.choice.endswith("/async")
        from comfy.memory_management import vram_aligned_size

        requested = missing = 0
        for l in (block.mlp.fc1, block.mlp.fc2, block.attn.qkv_proj, block.attn.out_proj):
            pre = getattr(l, "_prefetch", None)
            if pre is None:
                missing += 1
            elif not pre["resident"]:
                requested += vram_aligned_size([l.weight, l.bias])
        self.traffic.append((missing, requested))

    def finish(self, winner):
        self.choice = winner
        self.fast.overlap = winner.endswith("/async")
        self.fast.plans[self.fast.ffn_key]["selected"] = winner.split("/")[0]
        self.done = True

    def end(self, *_):
        if self.done or self.pos < 3 or not self.fast.tune:
            return
        self.last = torch.cuda.Event(enable_timing=True)
        self.last.record()
        if self.pos == 3:
            return
        self.events.append(self.last)
        if len(self.traffic) < len(self.seq):
            return
        self.last.synchronize()
        times = [
            (a.elapsed_time(b), *traffic)
            for a, b, traffic in zip(self.events[:-1], self.events[1:], self.traffic, strict=True)
        ]
        summary = choose_window(self.seq, times, self.initial)
        self.fast.plans[self.key] = summary
        self.finish(summary["selected"])
        print("H3 full-block selection", self.choice, flush=True)


class Ahead:
    """Decode already-prefetched weights on a second CUDA stream during attention."""

    def __init__(self):
        self.stream = None
        self.pending = {}

    def enqueue(self, layers, x, stage):
        from comfy.model_prefetch import pause_malloc_graph

        if self.pending:
            raise RuntimeError("Weight pipeline not drained")
        if not x.is_cuda or any(getattr(l, "_prefetch", None) is None for l in layers):
            return 0
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=x.device)
        main = torch.cuda.current_stream(x.device)
        self.stream.wait_stream(main)
        # Comfy holds these packets until the next block. Do not enqueue another file read.
        with pause_malloc_graph(), torch.cuda.stream(self.stream):
            for layer in layers:
                ctx = ExitStack()
                try:
                    weight = ctx.enter_context(stage(layer, x.new_empty(0)))
                    weight.record_stream(main)
                    event = self.stream.record_event()
                    self.pending[layer] = (weight, ctx, event)
                except BaseException:
                    ctx.close()
                    raise
        return len(self.pending)

    @contextmanager
    def take(self, layer, x, stage):
        item = self.pending.pop(layer, None)
        if item is None:
            with stage(layer, x) as weight:
                yield weight
        else:
            weight, ctx, ready = item
            with ctx:
                torch.cuda.current_stream(x.device).wait_event(ready)
                yield weight

    def drain(self):
        if self.stream is not None:
            self.stream.synchronize()
        for _, ctx, _ in self.pending.values():
            ctx.close()
        self.pending.clear()
