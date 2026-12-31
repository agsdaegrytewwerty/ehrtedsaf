"""Reusable FFV1 level-3, range_tab, 256-slice, context-0 first-pass counts.

The asset is a single FFmpeg pass-log row, stored as XZ-compressed little-endian
uint32 values grouped by byte plane. Only the encoder needs it. Each MOV carries its own decoder state.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


_ASSET = Path(__file__).with_name("ffv1-256.u32.xz")
_DISABLED = False


def _read_log(path):
    import lzma
    packed = path.read_bytes()
    if hashlib.sha256(packed).hexdigest() != "c94656cb16cc0e9713a67b0ceffebfc2f17cbcacdace7ed99e05d5a5c886b66c":
        raise ValueError("Unexpected FFV1 statistics asset")
    planes = lzma.decompress(packed)
    data = bytearray(4 * 527169)
    for i in range(4):
        data[i::4] = planes[i * 527169:(i + 1) * 527169]
    counts = struct.unpack("<527169I", data)
    raw = (" ".join(map(str, counts)) + "\n").encode("ascii")
    if hashlib.sha256(raw).hexdigest() != "2fc321ebde9cbfca9b9ff7360de0694f0a3e5f26947009afd3e5749841eed08b":
        raise ValueError("Unexpected FFV1 pass log")
    return raw


def pass_args(tmp, raw):
    if raw is None:
        return []
    (tmp / "common-0.log").write_bytes(raw)
    return ["-pass:v", "2", "-passlogfile:v", str(tmp / "common")]


@lru_cache(maxsize=1)
def _checked_log(ffmpeg, mtime, flags):
    # Test the installed encoder before taking anything from a one-shot VAE pipe.
    raw = _read_log(_ASSET)
    rgb = bytes(range(256)) * (256 * 3)
    base = [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-filter_threads", "1"]
    with tempfile.TemporaryDirectory(prefix="h3-ffv1-") as tmp:
        path = Path(tmp) / "probe.mov"
        subprocess.run(base + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", "256x256",
                       "-framerate", "24", "-i", "pipe:0", *flags, "-threads:v", "2",
                       *pass_args(Path(tmp), raw), str(path)], input=rgb, check=True, timeout=15)
        decoded = subprocess.check_output(base + ["-threads", "2", "-i", str(path),
                       "-f", "rawvideo", "-threads:v", "1", "-pix_fmt", "rgb24", "pipe:1"], timeout=15)
        if decoded != rgb:
            raise ValueError("FFV1 statistics self-test pixel mismatch")
    print("H3 FFV1 shared statistics verified", flush=True)
    return raw


def disable(exc):
    global _DISABLED
    _DISABLED = True
    print(f"H3 FFV1 shared statistics disabled ({type(exc).__name__})", flush=True)


def profile(shape, fps, flags):
    if _DISABLED or os.environ.get("PROJECTSWIFT_H3_FFV1_STATS") == "0":
        return None
    count, h, w, channels = shape
    if (count, fps, channels) != (124, 24, 3) or sorted((w, h)) not in ([672, 896], [1344, 1792]):
        return None
    try:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            return _checked_log(ffmpeg, os.stat(ffmpeg).st_mtime_ns, tuple(flags))
    except Exception as exc:
        # FFmpeg pass-log syntax is version-specific. Ordinary FFV1 stays available.
        disable(exc)
    return None
