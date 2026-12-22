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
def _load_bmm(
    path: str, kind: str
) -> Callable[[int, int, int, int, int, int, int], int]:
    native_bmm = ctypes.CDLL(path)[f"flaggems_k3_bmm_{kind}_v1"]
    native_bmm.argtypes = (ctypes.c_void_p,) * 3 + (ctypes.c_int,) * 4
    native_bmm.restype = ctypes.c_int
    return native_bmm


def overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Check byte spans, conservatively including holes in strided views."""
    if a.device != b.device or any(
        t.layout != torch.strided or t.numel() == 0 for t in (a, b)
    ):
        return False
    a_start, b_start = a.data_ptr(), b.data_ptr()
    a_end = a_start + a.element_size() * (
        1 + sum((size - 1) * stride for size, stride in zip(a.shape, a.stride()))
    )
    b_end = b_start + b.element_size() * (
        1 + sum((size - 1) * stride for size, stride in zip(b.shape, b.stride()))
    )
    return a_start < b_end and b_start < a_end


def try_k3_bmm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> bool:
    """Attempt native BMM after the caller ensures opt-in and nonoverlapping output."""
    if not is_k3_host():
        return False
    if not all(
        t.device.type == "cpu"
        and t.layout == torch.strided
        and t.dtype == torch.float16
        and t.ndim == 3
        and t.is_contiguous()
        and not t.requires_grad
        and not t.is_neg()
        for t in (a, b, out)
    ):
        return False

    batch, m, k = a.shape
    _, _, n = b.shape
    if (
        b.shape != (batch, k, n)
        or out.shape != (batch, m, n)
        or not all(0 < dim < 2**31 for dim in (batch, m, n, k))
    ):
        return False

    use_ime = min(m, n, k) >= 256 and m % 16 == n % 32 == k % 8 == 0
    kind = "ime" if use_ime else "rvv"
    alignment = 8 if use_ime else 2
    a_ptr, b_ptr, out_ptr = a.data_ptr(), b.data_ptr(), out.data_ptr()
    if any(not ptr or ptr % alignment for ptr in (a_ptr, b_ptr, out_ptr)):
        return False

    try:
        cpus = os.sched_getaffinity(0)
    except OSError as exc:
        raise RuntimeError("Cannot verify K3 BMM caller A100 affinity") from exc
    if not cpus or not cpus.issubset(range(8, 16)):
        raise RuntimeError("K3 BMM must be launched via aix on A100 cores (8-15)")

    library = os.getenv("TRITON_RISCV_K3_BMM_LIB")
    if not library:
        raise RuntimeError("Set TRITON_RISCV_K3_BMM_LIB to the built K3 BMM helper")
    try:
        native_bmm = _load_bmm(os.path.abspath(library), kind)
    except (OSError, AttributeError, ValueError) as exc:
        raise RuntimeError(f"Cannot load the K3 BMM {kind} helper: {library}") from exc

    status = native_bmm(a_ptr, b_ptr, out_ptr, batch, m, n, k)
    if status == errno.ENOTSUP:
        raise RuntimeError("K3 BMM requires eight A100 workers with VLEN=1024")
    if status:
        raise RuntimeError(f"K3 BMM {kind} helper failed with status {status}")
    return True
