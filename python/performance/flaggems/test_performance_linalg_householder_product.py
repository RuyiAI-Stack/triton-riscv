"""FlagGems CPU benchmark for linalg_householder_product; extracted from linalg_householder_product, linalg_lu_factor, orgqr."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _batch_count(shape):
    batch = 1
    for dim in shape:
        batch *= dim
    return batch


@triton.jit
def _orgqr_kernel(A_ptr, tau_ptr, Q_ptr, m, n, k, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = (offs[:, None] < m) & (offs[None, :] < n)
    base = pid * m * n
    reflectors = tl.load(
        A_ptr + base + offs[:, None] * n + offs[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    Q = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)
    for rev in range(BLOCK):
        col = k - 1 - rev
        active = (col >= 0) & (col < k)
        v = tl.sum(tl.where(offs[None, :] == col, reflectors, 0.0), axis=1)
        v = tl.where(offs > col, v, 0.0)
        v = tl.where(offs == col, 1.0, v)
        tau = tl.load(tau_ptr + pid * k + col, mask=active, other=0.0)
        for j in range(BLOCK):
            use = active & (j < n) & (j >= col)
            colj = tl.sum(tl.where(offs[:, None] == j, Q, 0.0), axis=0)
            # Q is stored row-major; column j is Q[:, j].
            colj = tl.sum(tl.where(offs[None, :] == j, Q, 0.0), axis=1)
            dot = tl.sum(tl.where(offs >= col, v * colj, 0.0))
            colj = colj - tau * v * dot
            Q = tl.where((offs[None, :] == j) & use, colj[:, None], Q)
    tl.store(Q_ptr + base + offs[:, None] * n + offs[None, :], Q, mask=mask)


def _block_for(n):
    block = 1
    while block < n:
        block *= 2
    return max(block, 1)


def orgqr(A, tau):
    m, n = A.shape[-2], A.shape[-1]
    k = tau.shape[-1]
    batch = _batch_count(A.shape[:-2])
    reflectors = A.reshape(batch, m, n).contiguous()
    tau_b = tau.reshape(batch, k).contiguous()
    out = torch.empty_like(reflectors)
    if batch > 0:
        _orgqr_kernel[(batch,)](
            reflectors, tau_b, out, m, n, k, BLOCK=_block_for(max(m, n))
        )
    return out.reshape(A.shape)


def linalg_householder_product(A, tau):
    return orgqr(A, tau)


def bench_linalg_householder_product(batch, n):
    a = torch.randn(batch, 2 * n, n, dtype=torch.float32)
    packed, tau = torch.geqrf(a)
    benchmark.compare_providers(
        f"linalg_householder_product(batch={batch}, n={n})",
        {
            "torch": lambda: torch.linalg.householder_product(packed, tau),
            "triton-riscv": lambda: linalg_householder_product(packed, tau),
        },
        rtol=1e-4,
        atol=2e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (983040, 4),
        (655360, 6),
        (524288, 8),
    ]:
        bench_linalg_householder_product(*shape)
