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
def _load_mv(path: str) -> Callable[[int, int, int, int, int], int]:
    native_mv = ctypes.CDLL(path).flaggems_k3_mv_rvv_v1
    native_mv.argtypes = (ctypes.c_void_p,) * 3 + (ctypes.c_int,) * 2
    native_mv.restype = ctypes.c_int
    return native_mv


def try_k3_mv(matrix: torch.Tensor, vec: torch.Tensor, out: torch.Tensor) -> bool:
    """Attempt native RVV with the original inputs and the caller's fresh output."""
    if not is_k3_host() or not all(
        t.device.type == "cpu"
        and t.device == matrix.device
        and t.layout == torch.strided
        and t.dtype == torch.float16
        and t.is_contiguous()
        and not t.requires_grad
        and not t.is_neg()
        for t in (matrix, vec, out)
    ):
        return False
    if matrix.ndim != 2:
        return False

    rows, cols = matrix.shape
    if (
        vec.shape != (cols,)
        or out.shape != (rows,)
        or rows < 128
        or cols < 128
        or rows % 16 != 0
        or cols % 128 != 0
        or rows * cols >= 2**31
    ):
        return False

    matrix_ptr, vec_ptr, out_ptr = (t.data_ptr() for t in (matrix, vec, out))
    if any(not ptr or ptr % 2 for ptr in (matrix_ptr, vec_ptr, out_ptr)):
        return False

    try:
        cpus = os.sched_getaffinity(0)
    except OSError as exc:
        raise RuntimeError("Cannot verify K3 RVV mv caller A100 affinity") from exc
    if not cpus or not cpus.issubset(range(8, 16)):
        raise RuntimeError("K3 RVV mv must be launched via aix on A100 cores (8-15)")

    library = os.getenv("TRITON_RISCV_K3_MV_LIB")
    if not library:
        raise RuntimeError("Set TRITON_RISCV_K3_MV_LIB to the built K3 RVV mv helper")
    try:
        native_mv = _load_mv(os.path.abspath(library))
    except (OSError, AttributeError, ValueError) as exc:
        raise RuntimeError(f"Cannot load the K3 RVV mv helper: {library}") from exc

    status = native_mv(matrix_ptr, vec_ptr, out_ptr, rows, cols)
    if status == errno.ENOTSUP:
        raise RuntimeError(
            "K3 RVV mv requires eight A100 workers with VLEN=1024 (ENOTSUP)"
        )
    if status:
        raise RuntimeError(f"K3 RVV mv helper failed with status {status}")
    return True
