"""Small NVRTC loader. Compilation also works without a driver or GPU."""

import ctypes as C
import sys
from functools import lru_cache
from pathlib import Path

P = C.c_void_p


def check(rc):
    if rc:
        raise RuntimeError(f"CUDA call failed with status {rc}")


def library():
    errors = []
    libs = [f"libnvrtc.so.{v}" for v in ("13", "12")]
    for folder in map(Path, sys.path):
        for sub in ("nvidia/cu13/lib", "nvidia/cuda_nvrtc/lib"):
            libs.extend(str(p) for p in (folder / sub).glob("libnvrtc.so*"))
    for name in libs:
        try:
            return C.CDLL(name)
        except OSError as exc:
            errors.append(str(exc))
    raise RuntimeError("NVRTC unavailable " + str(errors))


def compile_code(sm=120):
    lib = library()
    prog = P()
    src = Path(__file__).with_name("fast.cu").read_bytes()
    check(lib.nvrtcCreateProgram(C.byref(prog), src, b"h3.cu", 0, None, None))
    try:
        args = [f"--gpu-architecture=sm_{sm}".encode(), b"--std=c++17", b"--fmad=false"]
        code = lib.nvrtcCompileProgram(prog, len(args), (C.c_char_p * len(args))(*args))
        n = C.c_size_t()
        if code:
            check(lib.nvrtcGetProgramLogSize(prog, C.byref(n)))
            b = C.create_string_buffer(n.value)
            check(lib.nvrtcGetProgramLog(prog, b))
            raise RuntimeError(b.value.decode())
        check(lib.nvrtcGetCUBINSize(prog, C.byref(n)))
        buf = C.create_string_buffer(n.value)
        check(lib.nvrtcGetCUBIN(prog, buf))
        if not buf.raw.startswith(b"\x7fELF"):
            raise ValueError("No CUDA device binary")
        return buf.raw
    finally:
        check(lib.nvrtcDestroyProgram(C.byref(prog)))


class Library:
    def __init__(self, device):
        import torch

        torch.cuda.current_stream(device)
        major, minor = torch.cuda.get_device_capability(device)
        self.binary = compile_code(major * 10 + minor)
        self.driver = C.CDLL("libcuda.so.1")
        self.module = P()
        check(self.driver.cuModuleLoadData(C.byref(self.module), self.binary))
        self.functions = {}
        for name in ("swiglu", "norm_mod", "modulate", "residual", "counts", "encode", "decode"):
            fn = P()
            check(self.driver.cuModuleGetFunction(C.byref(fn), self.module, name.encode()))
            self.functions[name] = fn

    def launch(self, name, grid, *values):
        import torch

        stream = torch.cuda.current_stream()
        if any(
            v.device != stream.device or not v.is_contiguous()
            for v in values
            if not isinstance(v, (int, float))
        ):
            raise ValueError("Inconsistent kernel device or strides")
        args = [
            C.c_int(v) if isinstance(v, int) else C.c_float(v) if isinstance(v, float) else P(v.data_ptr())
            for v in values
        ]
        addresses = (P * len(args))(*(C.addressof(p) for p in args))
        gx, gy = grid
        if not (0 < gx < 2**31 and 0 < gy <= 65535):
            raise ValueError("Invalid CUDA grid")
        check(
            self.driver.cuLaunchKernel(
                self.functions[name], gx, gy, 1, 256, 1, 1, 0, P(stream.cuda_stream), addresses, None
            )
        )


@lru_cache(None)
def kernels(device):
    return Library(device)
