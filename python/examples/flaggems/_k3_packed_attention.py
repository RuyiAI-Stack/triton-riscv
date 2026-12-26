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
def _load_decode(path: Path) -> Callable[[int, int, int, int, int, int], int]:
    try:
        decode = ctypes.CDLL(str(path)).flaggems_k3_packed_decode_v1
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot load the K3 packed IME attention helper: {path}"
        ) from exc
    decode.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_size_t,)
    decode.restype = ctypes.c_int
    return decode


def try_k3_packed_decode(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        query.shape != (1, 8, 1, 128)
        or key.ndim != 4
        or key.shape[:2] != (1, 8)
        or not 1 <= key.shape[2] <= 4096
        or key.shape[3] != 128
        or key.shape != value.shape
        or any(
            t.device.type != "cpu"
            or t.dtype != torch.float16
            or t.layout != torch.strided
            or not t.is_contiguous()
            or t.requires_grad
            or t.is_neg()
            for t in (query, key, value)
        )
        or not is_k3_host()
    ):
        return None

    q, k, v = (t.data_ptr() for t in (query, key, value))
    if q % 8 or k % 8:
        return None

    cpus = os.sched_getaffinity(0)
    if not cpus or not cpus.issubset(range(8, 16)):
        raise RuntimeError(
            "K3 packed IME attention must be launched via aix on A100 cores (8-15)"
        )
    library = os.environ.get("TRITON_RISCV_K3_PACKED_ATTENTION_LIB")
    if not library:
        raise RuntimeError(
            "Set TRITON_RISCV_K3_PACKED_ATTENTION_LIB to the built K3 helper"
        )

    decode = _load_decode(Path(library).resolve())
    out = torch.empty_like(query)
    log2_lse = torch.empty(query.shape[:-1], device=query.device, dtype=torch.float32)
    status = decode(q, k, v, out.data_ptr(), log2_lse.data_ptr(), key.shape[2])
    if status == errno.ENOTSUP:
        raise RuntimeError(
            "K3 packed IME attention requires A100 OpenMP workers with VLEN=1024"
        )
    if status:
        raise RuntimeError(
            f"K3 packed IME attention helper failed: {os.strerror(status)}"
        )
    return out, log2_lse
