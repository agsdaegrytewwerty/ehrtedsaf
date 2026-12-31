"""Small worker status routes. File uploads and downloads use native ComfyUI endpoints."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
from aiohttp import web
from server import PromptServer


@PromptServer.instance.routes.get("/startup_status")
async def startup_status(request):
    from swifth3.transfer import READY
    if not READY.is_set():
        return web.json_response({"label":"launch","ready":False,"detail":"Waiting for H3 runtime"})
    return web.json_response({"label": "ready", "ready": True, "eta_text": "", "detail": "H3 worker ready"})


def _container_memory(root=Path("/sys/fs/cgroup")):
    # Report the container's own usage, including page cache. Do not pass host
    # memory totals through as a container allocation when there is no limit.
    try:
        used = int((root / "memory.current").read_text())
        limit = int((root / "memory.max").read_text())
    except (OSError, ValueError):
        return {}
    if used < 0 or limit <= 0:
        return {}
    return {"container_ram_used_mb": used // (1024 ** 2), "container_ram_limit_mb": limit // (1024 ** 2)}


def _gpu_rows(csv_text):
    gpus = []
    memory = _container_memory()
    for line in csv_text.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) < 5:
            continue
        used, total, power, clock, state = fields[:5]
        gpu = dict(memory, perf_text=state)
        for key, value in zip(("memory_used_mb", "memory_total_mb", "temperature_c", "utilization_gpu_pct"),
                              [used, total] + fields[5:7]):
            try:
                gpu[key] = int(value)
            except ValueError:
                pass  # Some drivers return N/A for individual sensors.
        if power.replace(".", "", 1).isdigit():
            gpu["power_text"] = f"{power}W"
            # Keep power_text at native precision for existing scheduling rules.
            if len(fields) >= 8 and fields[7].replace(".", "", 1).isdigit():
                limit = float(fields[7])
                if 0 < limit <= 10000:
                    gpu["power_limit_w"] = limit
        if clock.isdigit():
            gpu["clock_text"] = f"{clock}MHz"
        gpus.append(gpu)
    return gpus


def _query_gpus():
    query = "memory.used,memory.total,power.draw,clocks.sm,pstate"
    sensors = query + ",temperature.gpu,utilization.gpu"
    for fields in (sensors + ",power.limit", sensors, query):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=" + fields,
                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5)
            return _gpu_rows(result.stdout)
        except subprocess.CalledProcessError:
            continue
    return []


@PromptServer.instance.routes.get("/gpu_stats")
async def gpu_stats(request):
    try:
        rows = await asyncio.to_thread(_query_gpus)
    except (OSError, ValueError, subprocess.SubprocessError):
        rows = []
    return web.json_response({"gpus": rows}, headers={"Cache-Control": "no-store"})


@PromptServer.instance.routes.get("/projectswift/h3/profile")
async def h3_profile(request):
    return web.json_response(json.loads((Path(__file__).parent / "h3_runtime.json").read_text()))


NODE_CLASS_MAPPINGS = {}
