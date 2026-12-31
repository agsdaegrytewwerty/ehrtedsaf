"""Stream H3's decoded frames to FFV1 without publishing intermediate stills."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import ffv1_seed


_PROFILE = [
    "-c:v", "ffv1", "-level", "3", "-g", "1", "-coder", "range_tab",
    "-context", "0", "-slices", "256", "-slicecrc", "1", "-pix_fmt", "bgr0",
]


def _pcm16(audio):
    # The previous SaveAudio path feeds packed float32 to PyAV's 16-bit FLAC
    # encoder. Use the same libswresample conversion without an intermediate FLAC.
    import av
    batch = audio["waveform"]
    if len(batch) != 1 or batch[0].shape[0] not in (1, 2):
        raise ValueError("Expected one mono or stereo track")
    waveform = batch[0].cpu()
    rate, channels = int(audio["sample_rate"]), waveform.shape[0]
    layout = "mono" if channels == 1 else "stereo"
    packed = waveform.movedim(0, 1).reshape(1, -1).float().numpy()
    source = av.AudioFrame.from_ndarray(packed, format="flt", layout=layout)
    source.sample_rate = rate
    source.pts = 0
    converter = av.AudioResampler(format="s16", layout=layout, rate=rate)
    chunks = converter.resample(source) + converter.resample(None)
    data = b"".join(x.to_ndarray().astype("<i2", copy=False).tobytes() for x in chunks)
    if not data or len(data) != 2 * waveform.shape[1] * channels:
        raise ValueError("H3 audio length changed")
    return data, rate, channels


def _rgb(image):
    import numpy as np
    # Identical multiply, clamp and truncation to ComfyUI SaveImage.
    return np.clip(255. * image.cpu().numpy(), 0, 255).astype(np.uint8, order="C")


def encode_movie(directory, images, audio, fps, progress=None, *, verified=None, rgb_ready=False):
    stats = ffv1_seed.profile(images.shape, fps, _PROFILE)
    try:
        return _encode_movie(directory, images, audio, fps, progress, verified, rgb_ready, stats)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if stats is None:
            raise
        ffv1_seed.disable(exc)
        if rgb_ready:
            # Movie.save owns stream cancellation and re-decodes the existing latents
            # into a tensor. Never try to replay a partially consumed FramePipe.
            raise
        return _encode_movie(directory, images, audio, fps, progress, verified, rgb_ready, None)


# Feature probe for the launcher, which also supports earlier worker images.
encode_shared_movie = encode_movie


def _encode_movie(directory, images, audio, fps, progress, verified, rgb_ready, stats):
    count, height, width, channels = images.shape
    if channels != 3 or count < 1 or not 1 <= fps <= 120:
        raise ValueError("Expected RGB video")
    pcm, rate, nch = _pcm16(audio)
    # Leave capacity for the next render even on hosts with fewer cores.
    threads = str(min(12, max(2, (os.cpu_count() or 4) // 2)))
    base = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-filter_threads", "2"]
    with tempfile.TemporaryDirectory(dir=directory, prefix=".ffv1-") as stage:
        tmp = Path(stage)
        track, movie = tmp / "track.pcm", tmp / "video.mov"
        track.write_bytes(pcm)
        args = base + [
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0",
            "-f", "s16le", "-ar", str(rate), "-ac", str(nch), "-i", str(track),
            "-map", "0:v:0", "-map", "1:a:0", "-fps_mode", "passthrough",
            *_PROFILE,
            "-threads:v", threads, "-color_range", "pc", "-colorspace", "rgb",
            *ffv1_seed.pass_args(tmp, stats), "-c:a", "copy", "-video_track_timescale", str(fps * 512),
            "-movflags", "+faststart", str(movie)]
        pixels = hashlib.sha256()
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as encoder:
            try:
                for idx, image in enumerate(images):
                    rgb = image if rgb_ready else _rgb(image)
                    pixels.update(rgb)
                    encoder.stdin.write(rgb)
                    if progress and (idx % 6 == 0 or idx == count - 1):
                        progress(idx + 1)
                encoder.stdin.close()
                if encoder.wait(timeout=120):
                    raise ValueError("FFV1 encoding failed")
            finally:
                if encoder.poll() is None:
                    encoder.kill()
        hashes = subprocess.check_output(base + [
            "-threads", threads, "-i", str(movie), "-map", "0:v:0", "-map", "0:a:0",
            "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-c:v", "rawvideo",
            "-threads:v", "2", "-c:a", "pcm_s16le", "-f", "streamhash", "-hash", "sha256", "-"],
            timeout=180, text=True)
        if hashes.splitlines() != ["0,v,SHA256=" + pixels.hexdigest(),
                                   "1,a,SHA256=" + hashlib.sha256(pcm).hexdigest()]:
            raise ValueError("FFV1 RGB or audio verification failed")
        if verified is not None:
            verified.update(rgb=pixels.hexdigest(), pcm=hashlib.sha256(pcm).hexdigest(),
                            rate=rate, channels=nch, frames=count, fps=fps, width=width, height=height)
        with movie.open("rb") as stream:
            os.fsync(stream.fileno())
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        filename = f"h3_{digest}.mov"
        os.replace(movie, Path(directory) / filename)
        return filename


class ProjectSwiftSaveH3FFV1:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "audio": ("AUDIO",),
                             "filename_prefix": ("STRING", {"default": "projectswift/h3/clip"}),
                             "fps": ("INT", {"default": 24, "min": 1, "max": 120})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "ProjectSwift"

    def save(self, images, audio, filename_prefix, fps):
        import folder_paths
        import comfy.utils
        directory, _, _, folder, _ = folder_paths.get_save_image_path(
            filename_prefix + "_ffv1/clip", folder_paths.get_output_directory())
        progress = comfy.utils.ProgressBar(len(images) + 1)
        try:
            filename = encode_movie(directory, images, audio, fps, progress.update_absolute)
        except (OSError, ValueError, subprocess.SubprocessError, ImportError) as exc:
            # Preserve the render on codec failure without running the sampler again.
            print(f"H3 FFV1 unavailable ({type(exc).__name__}). Saving recovery frames and audio.")
            from nodes import SaveImage
            from comfy_api.latest._ui import AudioSaveHelper, FolderType
            ui = SaveImage().save_images(images, filename_prefix + "_png/frame")["ui"]
            ui["audio"] = AudioSaveHelper.save_audio(audio, filename_prefix + "_audio/audio", FolderType.output, None)
            return {"ui": ui}
        progress.update_absolute(len(images) + 1)
        return {"ui": {"videos": [{"filename": filename, "subfolder": folder, "type": "output"}]}}


def available():
    try:
        return shutil.which("ffmpeg") and "Encoder ffv1 " in subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-h", "encoder=ffv1"], timeout=8, text=True)
    except (OSError, subprocess.SubprocessError):
        return False
