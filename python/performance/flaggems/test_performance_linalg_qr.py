"""FlagGems CPU benchmark for linalg_qr; extracted from geqrf, linalg_lu_factor, linalg_qr, orgqr."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_MAX_N = 32


def _batch_count(shape):
    batch = 1
    for dim in shape:
        batch *= dim
    return batch


def _block_for(n):
    block = 1
    while block < n:
        block *= 2
    return max(block, 1)


@triton.jit
def _geqrf_kernel(A_ptr, tau_ptr, m, n, k_tau, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = (offs[:, None] < m) & (offs[None, :] < n)
    base = pid * m * n
    A = tl.load(
        A_ptr + base + offs[:, None] * n + offs[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    kmax = n if m > n else m
    for k in range(BLOCK):
        active = k < kmax
        col = tl.sum(tl.where(offs[None, :] == k, A, 0.0), axis=1)
        alpha = tl.sum(tl.where(offs == k, col, 0.0))
        tail = tl.sum(tl.where(offs > k, col * col, 0.0))
        xnorm = tl.sqrt(tail)
        sign = tl.where(alpha < 0, -1.0, 1.0)
        beta = -sign * tl.sqrt(alpha * alpha + xnorm * xnorm)
        no_reflect = active & (xnorm == 0) & (alpha >= 0)
        tau = tl.where(no_reflect, 0.0, (beta - alpha) / tl.where(beta == 0, 1.0, beta))
        tau = tl.where(active, tau, 0.0)
        denom = alpha - beta
        safe = tl.where(tl.abs(denom) > 0, denom, 1.0)
        v = tl.where(offs > k, col / safe, 0.0)
        v = tl.where(offs == k, 1.0, v)
        v = tl.where(no_reflect, tl.where(offs == k, 1.0, 0.0), v)
        stored = tl.where(offs > k, v, col)
        stored = tl.where(offs == k, tl.where(no_reflect, alpha, beta), stored)
        A = tl.where((offs[None, :] == k) & active, stored[:, None], A)
        tl.store(tau_ptr + pid * k_tau + k, tau, mask=active)
        # Apply H to the trailing columns. Rows below k and the pivot row.
        for j in range(BLOCK):
            use = active & (j > k) & (j < n)
            colj = tl.sum(tl.where(offs[None, :] == j, A, 0.0), axis=1)
            dot = tl.sum(tl.where(offs >= k, v * colj, 0.0))
            colj = colj - tau * v * dot
            A = tl.where((offs[None, :] == j) & use, colj[:, None], A)
    tl.store(A_ptr + base + offs[:, None] * n + offs[None, :], A, mask=mask)


def geqrf(A):
    if A.ndim < 2:
        raise RuntimeError("geqrf: expected a matrix")
    if A.dtype != torch.float32:
        raise NotImplementedError("geqrf: only float32 is implemented")
    m, n = A.shape[-2], A.shape[-1]
    if max(m, n) > _MAX_N:
        raise NotImplementedError(f"geqrf: tile supports size<={_MAX_N}")
    batch = _batch_count(A.shape[:-2])
    work = A.reshape(batch, m, n).contiguous().clone()
    k = min(m, n)
    tau = torch.zeros((batch, k), dtype=A.dtype, device=A.device)
    block = _block_for(max(m, n))
    if batch > 0 and k > 0:
        _geqrf_kernel[(batch,)](work, tau, m, n, k, BLOCK=block)
    return work.reshape(A.shape), tau.reshape(A.shape[:-2] + (k,))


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


def linalg_qr(A, mode="reduced"):
    if mode not in ("reduced", "complete"):
        raise NotImplementedError(f"linalg_qr: mode {mode} is not implemented")
    factor, tau = geqrf(A)
    m, n = A.shape[-2], A.shape[-1]
    k = min(m, n)
    q = orgqr(factor[..., :k].contiguous(), tau)
    r = torch.triu(factor)
    if mode == "reduced":
        r = r[..., :k, :]
    elif m != n:
        raise NotImplementedError("linalg_qr complete mode supports square matrices")
    return q, r


def bench_linalg_qr(batch, n):
    noise = torch.randn(batch, n, n, dtype=torch.float32)
    a = torch.eye(n) + (noise + noise.mT) * (0.025 / n)
    benchmark.compare_providers(
        f"linalg_qr(batch={batch}, n={n})",
        {
            "torch": lambda: torch.linalg.qr(a),
            "triton-riscv": lambda: linalg_qr(a),
        },
        rtol=1e-4,
        atol=2e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (983040, 4),
        (196608, 16),
        (524288, 8),
    ]:
        bench_linalg_qr(*shape)
