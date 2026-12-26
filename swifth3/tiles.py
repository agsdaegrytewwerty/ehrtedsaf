"""H3 video VAE row batching, static CUDA replay and a bounded FFV1 input."""

import queue
import threading
from unittest.mock import patch

import torch


class FramePipe:
    def __init__(self, meta):
        self.shape = (meta["frame_count"], meta["height"], meta["width"], 3)
        self.chunks = queue.Queue(maxsize=2)
        self.stop = threading.Event()
        self.sent = 0
        self.future = None

    def _put(self, value):
        while not self.stop.is_set():
            if self.future is not None and self.future.done():
                self.future.result()
                raise RuntimeError("Encoder ended before input completed")
            try:
                self.chunks.put(value, timeout=0.2)
                return
            except queue.Full:
                continue
        raise RuntimeError("Encoder cancelled")

    def push(self, chunk):
        if (
            chunk.ndim != 4
            or tuple(chunk.shape[1:]) != self.shape[1:]
            or chunk.dtype != torch.uint8
            or not chunk.is_contiguous()
            or chunk.is_cuda
            or self.sent + len(chunk) > self.shape[0]
        ):
            raise ValueError("Unexpected finalized video chunk")
        self._put(chunk.numpy())
        self.sent += len(chunk)

    def close(self):
        if self.sent != self.shape[0]:
            raise ValueError("Incomplete frame stream")
        self._put(None)

    def abort(self):
        self.stop.set()

    def __iter__(self):
        count = 0
        while not self.stop.is_set():
            try:
                data = self.chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            if data is None:
                if count != self.shape[0]:
                    raise ValueError("Missing frames")
                return
            count += len(data)
            yield from data
        raise RuntimeError("Video decode aborted")


class Writer:
    """Forward each completed CPU span exactly once, after all temporal blends."""

    def __init__(self, buffer, pipe):
        self.buffer, self.pipe = buffer, pipe
        self.shape = buffer.shape

    def __getitem__(self, sl):
        if len(sl) != 5 or any(sl[i] != slice(None) for i in (0, 1, 3, 4)) or sl[2].start != self.pipe.sent:
            raise ValueError("Unexpected temporal order")
        target = self.buffer[sl]

        class Target:
            def copy_(_, chunk):
                if target.shape != chunk.shape or chunk.dtype != torch.uint8:
                    raise ValueError("Wrong chunk")
                target.copy_(chunk)
                self.pipe.push(target.movedim(1, -1)[0])

        return Target()


class Replay:
    """One graph per exact tile batch. The blended output must own its storage."""

    def __init__(self, fn, x):
        self.x = torch.empty_like(x)
        self.x.copy_(x)
        main = torch.cuda.current_stream(x.device)
        self.side = torch.cuda.Stream(device=x.device)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            for _ in range(2):
                fn(self.x)
        main.wait_stream(self.side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.side, capture_error_mode="thread_local"):
            self.y = fn(self.x)
        # Compare a second input too, catching stale reads and captured host constants.
        from .fastpath import equal

        for ref in (x, x.flip(-1)):
            if not equal(self(ref), fn(ref)):
                raise ValueError("VAE graph changed the tile output")

    def __call__(self, x):
        if x.shape != self.x.shape or x.device != self.x.device or x.dtype != self.x.dtype:
            raise ValueError("Stale VAE capture geometry")
        self.x.copy_(x)
        self.graph.replay()
        return self.y.clone()


def row_decode(fn, row, starts, widths, ratio, batch):
    tiles = [row[..., i // ratio : (i + n) // ratio] for i, n in zip(starts, widths, strict=True)]
    results = [fn(torch.cat(tiles[k : k + batch])) for k in range(0, len(tiles), batch)]
    return results[0] if len(results) == 1 else torch.cat(results)


class RowTuner:
    def __init__(self, model, stats, saved):
        self.model, self.saved = model, saved
        self.native = model._decode_tile_row
        self.plans = stats.setdefault("tile_plans", {})
        self.graphs = {}
        self.calls = stats.setdefault("tile_calls", {})
        self.stats = stats

    def graph(self, x):
        key = (tuple(x.shape), x.dtype, x.device)
        if key not in self.graphs:
            self.graphs[key] = Replay(self.model._decode_pixels, x)
        return self.graphs[key](x)

    def row(self, z, starts, widths):
        from functools import partial

        from comfy import model_management as mm

        from .fastpath import reuse_or_screen

        n = len(starts)
        if not z.is_cuda or z.size(0) != 1 or len(set(widths)) != 1 or n <= 1:
            yield from self.native(z, starts, widths)
            return
        free = mm.get_free_memory(z.device)
        if free < 4 * 128 * 2**20:
            yield from self.native(z, starts, widths)
            return
        key = "vae/" + str((tuple(z.shape), tuple(starts), tuple(widths), str(z.dtype)))
        native = min(4, n)
        modes = {"base": (native, False), "graph_default": (native, True)}
        if n > native and n <= 12:
            modes.update(whole_row=(n, False), graph_whole_row=(n, True))
        choices = {
            k: partial(
                row_decode,
                self.graph if graph else self.model._decode_pixels,
                z,
                starts,
                widths,
                self.model.vae_ratio,
                batch,
            )
            for k, (batch, graph) in modes.items()
        }
        if key not in self.plans:
            # This is the same four-tile reference as the pinned decoder on a resident GPU.
            # Graph creation is excluded from replay timing and included in total decode time.
            try:
                from time import perf_counter

                start = perf_counter()
                plan = reuse_or_screen(choices, self.saved.get(key))
                plan["setup_s"] = perf_counter() - start
            except torch.cuda.OutOfMemoryError:
                plan = dict(selected="base", fallback="insufficient memory")
            self.plans[key] = plan
            batch, graph = modes[plan["selected"]]
            keep = {batch, n % batch} if graph else set()
            self.graphs = {k: g for k, g in self.graphs.items() if k[0][0] in keep}
        pick = self.plans[key]["selected"]
        batch, graph = modes[pick]
        self.calls[pick] = self.calls.get(pick, 0) + (n + batch - 1) // batch
        if pick == "base":
            yield from self.native(z, starts, widths)
        else:
            yield from choices[pick]().chunk(n)


def static_video_loader(nodes, filename):
    # H3 releases the DiT before VAE loading. Use fixed model storage for graph capture.
    import comfy.model_patcher as patcher

    with patch.object(patcher, "CoreModelPatcher", patcher.ModelPatcher):
        vae = nodes.VAELoader().load_vae(filename)[0]
    if vae.patcher.is_dynamic():
        raise RuntimeError("VAE graph capture needs stable parameters")
    vae.disable_offload = True
    return vae
