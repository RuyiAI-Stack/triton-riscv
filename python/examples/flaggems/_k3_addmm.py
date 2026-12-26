import ctypes
import errno
import os
import platform
from collections.abc import Callable
from functools import cache
from pathlib import Path

import torch


@cache
def is_k3_host() -> bool:
    if platform.system() != "Linux" or platform.machine() != "riscv64":
        return False
    try:
        compatible = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(c == b"spacemit,k3" or c.startswith(b"spacemit,k3-") for c in compatible)


@cache
def _load_addmm(path: str) -> Callable[[int, int, int, int, int, int, int], int]:
    native_addmm = ctypes.CDLL(path).flaggems_k3_addmm_ime_v1
    native_addmm.argtypes = (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 3
    native_addmm.restype = ctypes.c_int
    return native_addmm


def try_k3_addmm(
    bias: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, out: torch.Tensor
) -> bool:
    """Attempt native addmm after the caller ensures opt-in and disjoint output."""
    if not is_k3_host() or not all(
        t.device.type == "cpu"
        and t.layout == torch.strided
        and t.dtype == torch.float16
        and t.is_contiguous()
        and not t.requires_grad
        and not t.is_neg()
        for t in (mat1, mat2, bias, out)
    ):
        return False

    if mat1.ndim != 2 or mat2.ndim != 2:
        return False
    m, k = mat1.shape
    _, n = mat2.shape
    if (
        mat2.shape != (k, n)
        or bias.shape != (n,)
        or out.shape != (m, n)
        or min(m, n, k) < 256
        or max(m, n, k) >= 2**31
        or m % 16 != 0
        or n % 32 != 0
        or k % 8 != 0
    ):
        return False

    a_ptr, b_ptr, bias_ptr, out_ptr = (t.data_ptr() for t in (mat1, mat2, bias, out))
    if any(not ptr or ptr % 8 for ptr in (a_ptr, b_ptr, bias_ptr, out_ptr)):
        return False

    try:
        cpus = os.sched_getaffinity(0)
    except OSError as exc:
        raise RuntimeError("Cannot verify K3 addmm caller A100 affinity") from exc
    if not cpus or not cpus.issubset(range(8, 16)):
        raise RuntimeError("K3 addmm must be launched via aix on A100 cores (8-15)")

    library = os.getenv("TRITON_RISCV_K3_ADDMM_LIB")
    if not library:
        raise RuntimeError("Set TRITON_RISCV_K3_ADDMM_LIB to the built K3 addmm helper")
    try:
        native_addmm = _load_addmm(os.path.abspath(library))
    except (OSError, AttributeError, ValueError) as exc:
        raise RuntimeError(f"Cannot load the K3 addmm IME helper: {library}") from exc

    status = native_addmm(a_ptr, b_ptr, bias_ptr, out_ptr, m, n, k)
    if status == errno.ENOTSUP:
        raise RuntimeError("K3 addmm requires eight A100 workers with VLEN=1024")
    if status:
        raise RuntimeError(f"K3 addmm IME helper failed with status {status}")
    return True
