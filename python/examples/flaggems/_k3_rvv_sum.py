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
def _load_sum(path: str) -> Callable[[int, int, int], int]:
    native_sum = ctypes.CDLL(path).flaggems_k3_rvv_sum_v1
    native_sum.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    native_sum.restype = ctypes.c_int
    return native_sum


def can_use_k3_rvv_sum(
    inp: torch.Tensor, out: torch.Tensor | None, dtype: torch.dtype | None
) -> bool:
    """Check tensor eligibility before the Triton path can copy the input."""
    return (
        is_k3_host()
        and (dtype is None or dtype is torch.float32)
        and inp.device.type == "cpu"
        and inp.layout == torch.strided
        and inp.dtype is torch.float32
        and inp.is_contiguous()
        and inp.numel() >= 65536
        and not inp.requires_grad
        and not inp.is_neg()
        and (
            out is None
            or (
                out.device.type == "cpu"
                and out.layout == torch.strided
                and out.dtype is torch.float32
                and out.ndim == 0
                and not out.requires_grad
                and not out.is_neg()
            )
        )
    )


def try_k3_rvv_sum(inp: torch.Tensor, out: torch.Tensor, n: int) -> bool:
    """Write the sum of eligible tensors, or decline unaligned storage."""
    src, dst = inp.data_ptr(), out.data_ptr()
    alignment = ctypes.alignment(ctypes.c_float)
    if not src or not dst or src % alignment or dst % alignment:
        return False

    cpus = os.sched_getaffinity(0)
    if not cpus or not cpus.issubset(range(8, 16)):
        raise RuntimeError("K3 RVV sum must be launched via aix on A100 cores (8-15)")

    library = os.getenv("TRITON_RISCV_K3_RVV_SUM_LIB")
    if not library:
        raise RuntimeError(
            "Set TRITON_RISCV_K3_RVV_SUM_LIB to the built K3 RVV sum helper"
        )
    try:
        native_sum = _load_sum(os.path.abspath(library))
    except (OSError, AttributeError, ValueError) as exc:
        raise RuntimeError(f"Cannot load the K3 RVV sum helper: {library}") from exc

    status = native_sum(src, dst, n)
    if status == errno.ENOTSUP:
        raise RuntimeError("K3 RVV sum requires eight A100 workers with VLEN=1024")
    if status:
        raise RuntimeError(f"K3 RVV sum helper failed with status {status}")
    return True
