"""FlagGems CPU benchmark for lu_unpack; extracted from linalg_lu_factor, linalg_lu_solve, lu_unpack."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _apply_pivots_kernel(
    B_ptr, piv_ptr, n, nrhs, BLOCK: tl.constexpr, NRHS: tl.constexpr
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, NRHS)
    mask = (rows[:, None] < n) & (cols[None, :] < nrhs)
    base = pid * n * nrhs
    idx = rows[:, None] * nrhs + cols[None, :]
    X = tl.load(B_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
    for k in range(BLOCK):
        active = k < n
        p = tl.load(piv_ptr + pid * n + k, mask=active, other=k + 1) - 1
        is_k = rows[:, None] == k
        is_p = rows[:, None] == p
        row_k = tl.sum(tl.where(is_k, X, 0.0), axis=0)
        row_p = tl.sum(tl.where(is_p, X, 0.0), axis=0)
        swapped = tl.where(is_p, row_k[None, :], tl.where(is_k, row_p[None, :], X))
        X = tl.where(active, swapped, X)
    tl.store(B_ptr + base + idx, X, mask=mask)


def _block_for(n):
    block = 1
    while block < n:
        block *= 2
    return max(block, 1)


def _apply_lu_perm(batch, n, pivots):
    eye = torch.eye(n, dtype=torch.float32, device=pivots.device)
    eye = eye.expand(batch, n, n).contiguous().clone()

    piv = pivots.reshape(batch, n).to(torch.int32).contiguous()
    if batch and n:
        _apply_pivots_kernel[(batch,)](
            eye, piv, n, n, BLOCK=_block_for(n), NRHS=_block_for(n)
        )
    return eye


def lu_unpack(LU, pivots, unpack_data=True, unpack_pivots=True):
    n = LU.shape[-1]
    batch = 1
    for dim in LU.shape[:-2]:
        batch *= dim
    packed = LU.reshape(batch, n, n)
    piv = pivots.reshape(batch, n)
    p = _apply_lu_perm(batch, n, piv) if unpack_pivots else torch.empty(0)
    lower = torch.tril(packed, diagonal=-1)
    diag = torch.eye(n, dtype=LU.dtype, device=LU.device)
    l_factor = (lower + diag).reshape(LU.shape)
    u_factor = torch.triu(packed).reshape(LU.shape)
    if not unpack_data:
        l_factor = torch.empty(0, device=LU.device)
        u_factor = torch.empty(0, device=LU.device)
    return p.reshape(LU.shape), l_factor, u_factor


def bench_lu_unpack(batch, n):
    noise = torch.randn(batch, n, n, dtype=torch.float32) * (0.025 / n)
    a = torch.eye(n) + (noise + noise.mT)
    del noise
    factors, pivots = torch.linalg.lu_factor(a)
    benchmark.compare_providers(
        f"lu_unpack(batch={batch}, n={n})",
        {
            "torch": lambda: torch.lu_unpack(factors, pivots),
            "triton-riscv": lambda: lu_unpack(factors, pivots),
        },
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (1835008, 8),
        (655360, 16),
        (8388608, 4),
    ]:
        bench_lu_unpack(*shape)
