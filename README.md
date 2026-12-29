# GPU worker images

Linux x86-64 builds for NVIDIA GPUs.

| Build | GPU and runtime |
| --- | --- |
| [Blender 5.3](Dockerfile) | Headless Cycles with CUDA, OptiX, OSL and FFmpeg. Choose SM75, SM86, SM89, SM120 or `safe` for mixed GPUs. |
| [ComfyUI for SDXL](Dockerfile.comfyui) | CUDA 13 and SM86. Includes the checkpoint. |
| [H3 video](Dockerfile.h3) | CUDA 13, SM86 and 100 GiB of storage. Build `worker` for generation or `conditioning` for encoding. |

For RTX 5090, see the [H3 setup guide](h3-5090/README.md).

[Blender builds](.github/workflows/build-blender-cycles-runtime.yml) default to the audio profile. Use a tag containing `audio` for audio releases.

Pin images by digest. Submit workflows through the ComfyUI API. See [H3 startup options](scripts/projectswift-h3-startup.sh) for launch settings.
