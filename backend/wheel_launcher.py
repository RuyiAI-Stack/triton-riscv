"""Launch a serial Linux kernel when the wheel user has no host C++ compiler."""

import ctypes
import functools
import hashlib
from pathlib import Path
import subprocess
import tempfile

from triton.runtime.cache import get_cache_manager


class _MemRef(ctypes.Structure):
    _fields_ = [
        ("allocated", ctypes.c_void_p),
        ("aligned", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
    ]


_SCALARS = {
    "i1": ctypes.c_int32,
    "i8": ctypes.c_int8,
    "i16": ctypes.c_int16,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u1": ctypes.c_uint32,
    "u8": ctypes.c_uint8,
    "u16": ctypes.c_uint16,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "f32": ctypes.c_float,
    "fp32": ctypes.c_float,
    "fp64": ctypes.c_double,
}


@functools.cache
def _runner():
    directory = Path(__file__).resolve().parent / "bin"
    # Load by absolute path. The linked kernel records this library's SONAME,
    # so a cached kernel also works after moving or reinstalling the wheel.
    library = directory / "libtriton_riscv_runner.so"
    if not library.is_file() or not (directory / "ld.lld").is_file():
        raise RuntimeError(
            "Install the Triton-RISCV release wheel or provide g++ on PATH and Python development headers (Python.h)"
        )
    return directory, ctypes.CDLL(str(library))


@functools.cache
def _kernel(obj, name, signature):
    directory, runner = _runner()
    cache = get_cache_manager(
        hashlib.sha256(b"riscv-wheel-launch-v1" + obj).hexdigest()
    )
    path = cache.get_file("kernel.so")
    if path is None:
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "kernel.o", Path(tmp) / "kernel.so"
            source.write_bytes(obj)
            subprocess.run(
                [
                    directory / "ld.lld",
                    "-shared",
                    "-Bsymbolic",
                    source,
                    runner._name,
                    "-o",
                    output,
                ],
                check=True,
            )
            path = cache.put(output.read_bytes(), "kernel.so", binary=True)
    fn = getattr(ctypes.CDLL(path), name)
    args = []
    for ty in signature:
        if ty.startswith("*"):
            args.extend((ctypes.c_int64, ctypes.POINTER(_MemRef)))
        elif ty != "constexpr":
            args.append(_SCALARS[ty])
    fn.argtypes = [*args, *([ctypes.c_int] * 6)]
    fn.restype = None
    return fn


def make_launcher(signature, pre_launch=None):
    types = tuple(signature.values())

    def launch(
        nx, ny, nz, stream, obj, metadata, launch_metadata, enter, exit_hook, *values
    ):
        if pre_launch is not None:
            pre_launch()
        fn = _kernel(obj, metadata[6], types)
        if enter is not None:
            enter(launch_metadata)
        args = []
        for ty, value in zip(types, values, strict=True):
            if ty.startswith("*"):
                ptr = (
                    value
                    if value is None or isinstance(value, int)
                    else value.data_ptr()
                )
                if ptr is not None:
                    if not isinstance(ptr, int):
                        raise TypeError("data_ptr() must return an integer address")
                    if not 0 <= ptr <= ctypes.c_size_t(-1).value:
                        raise OverflowError(
                            "pointer is outside the native address range"
                        )
                args.extend((0, ctypes.byref(_MemRef(ptr, ptr, 0))))
            elif ty != "constexpr":
                args.append(value)
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    fn(*args, nx, ny, nz, x, y, z)
        if exit_hook is not None:
            exit_hook(launch_metadata)

    return launch
