"""Benchmark the spectral condition-number path from the FlagGems CPU example."""

import math
import sys
from collections import namedtuple
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_MAX_N = 32


def _check_batch_square(A, name):
    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise RuntimeError(f"{name}: expected a batch of square matrices")
    n = A.shape[-1]
    if n > _MAX_N:
        raise NotImplementedError(f"{name}: Triton tile supports n<={_MAX_N}, got {n}")
    if A.dtype != torch.float32:
        raise NotImplementedError(f"{name}: only float32 is implemented")
    return n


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


EigResult = namedtuple("EigResult", ["eigenvalues", "eigenvectors"])


@triton.jit
def _jacobi_rotate_kernel(A_ptr, V_ptr, n, p, q, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = (offs[:, None] < n) & (offs[None, :] < n)
    base = pid * n * n
    idx = offs[:, None] * n + offs[None, :]
    A = tl.load(A_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
    V = tl.load(V_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
    app = tl.sum(tl.where((offs == p)[:, None] & (offs == p)[None, :], A, 0.0))
    aqq = tl.sum(tl.where((offs == q)[:, None] & (offs == q)[None, :], A, 0.0))
    apq = tl.sum(tl.where((offs == p)[:, None] & (offs == q)[None, :], A, 0.0))
    small = tl.abs(apq) <= 1.0e-12 * (tl.abs(app) + tl.abs(aqq) + 1.0)
    tau = (aqq - app) / (2.0 * tl.where(tl.abs(apq) > 0, apq, 1.0))
    tsign = tl.where(tau < 0, -1.0, 1.0)
    t = tsign / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
    c = tl.where(small, 1.0, 1.0 / tl.sqrt(1.0 + t * t))
    s = tl.where(small, 0.0, t * c)
    col_p = tl.sum(tl.where(offs[None, :] == p, A, 0.0), axis=1)
    col_q = tl.sum(tl.where(offs[None, :] == q, A, 0.0), axis=1)
    A = tl.where(offs[None, :] == p, (c * col_p - s * col_q)[:, None], A)
    A = tl.where(offs[None, :] == q, (s * col_p + c * col_q)[:, None], A)
    row_p = tl.sum(tl.where(offs[:, None] == p, A, 0.0), axis=0)
    row_q = tl.sum(tl.where(offs[:, None] == q, A, 0.0), axis=0)
    A = tl.where(offs[:, None] == p, (c * row_p - s * row_q)[None, :], A)
    A = tl.where(offs[:, None] == q, (s * row_p + c * row_q)[None, :], A)
    vp = tl.sum(tl.where(offs[None, :] == p, V, 0.0), axis=1)
    vq = tl.sum(tl.where(offs[None, :] == q, V, 0.0), axis=1)
    V = tl.where(offs[None, :] == p, (c * vp - s * vq)[:, None], V)
    V = tl.where(offs[None, :] == q, (s * vp + c * vq)[:, None], V)
    tl.store(A_ptr + base + idx, A, mask=mask)
    tl.store(V_ptr + base + idx, V, mask=mask)


def linalg_eigh(A, UPLO="L"):
    n = _check_batch_square(A, "linalg_eigh")
    _ = UPLO
    batch = _batch_count(A.shape[:-2])
    work = 0.5 * (A + A.transpose(-1, -2))
    work = work.reshape(batch, n, n).contiguous()
    vecs = (
        torch.eye(n, dtype=A.dtype, device=A.device)
        .expand(batch, n, n)
        .contiguous()
        .clone()
    )
    block = _block_for(n)
    if batch > 0 and n > 1:
        for _sweep in range(10):
            for p in range(n):
                for q in range(p + 1, n):
                    _jacobi_rotate_kernel[(batch,)](work, vecs, n, p, q, BLOCK=block)
    eig = torch.diagonal(work.reshape(A.shape), dim1=-2, dim2=-1)
    vecs = vecs.reshape(A.shape)
    order = torch.argsort(eig, dim=-1)
    eig = torch.gather(eig, -1, order)
    vecs = torch.gather(vecs, -1, order.unsqueeze(-2).expand_as(vecs))
    return EigResult(eig, vecs)


def linalg_eigvalsh(A, UPLO="L"):
    return linalg_eigh(A, UPLO).eigenvalues


@triton.jit
def _gram_build_kernel(
    A,
    GRAM,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    batch = tl.program_id(0)
    i = tl.arange(0, BLOCK_K)
    j = tl.arange(0, BLOCK_K)
    rows = tl.arange(0, BLOCK_R)
    k_mask = i < K
    a_base = A + batch * M * N
    acc = tl.zeros((BLOCK_K, BLOCK_K), dtype=tl.float32)

    for row_start in range(0, ROWS, BLOCK_R):
        chunk_rows = row_start + rows
        row_mask = chunk_rows < ROWS

        if TALL:
            lhs = tl.load(
                a_base + chunk_rows[None, :] * N + i[:, None],
                mask=k_mask[:, None] & row_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            rhs = tl.load(
                a_base + chunk_rows[:, None] * N + j[None, :],
                mask=row_mask[:, None] & (j[None, :] < K),
                other=0.0,
            ).to(tl.float32)
        else:
            lhs = tl.load(
                a_base + i[:, None] * N + chunk_rows[None, :],
                mask=k_mask[:, None] & row_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            rhs = tl.load(
                a_base + j[None, :] * N + chunk_rows[:, None],
                mask=row_mask[:, None] & (j[None, :] < K),
                other=0.0,
            ).to(tl.float32)

        acc += tl.dot(lhs, rhs, out_dtype=tl.float32, allow_tf32=False)

    tl.store(
        GRAM + batch * K * K + i[:, None] * K + j[None, :],
        acc,
        mask=k_mask[:, None] & (j[None, :] < K),
    )


def _spectral_cond(A, p):
    m, n = A.shape[-2:]
    k = min(m, n)
    if k > _MAX_N:
        raise NotImplementedError(
            f"linalg_cond: Triton tile supports min(m, n)<={_MAX_N}"
        )
    # The Gram matrix uses the shorter axis, including for wide inputs. The
    # SVD kernel masks both axes, so partial tiles never access wrapped rows.
    scale = A.abs().amax(dim=(-2, -1), keepdim=True)
    normalized = (A / scale.masked_fill(scale == 0, 1)).contiguous()
    gram = A.new_empty((*A.shape[:-2], k, k))
    _gram_build_kernel[(math.prod(A.shape[:-2]),)](
        normalized,
        gram,
        M=m,
        N=n,
        K=k,
        ROWS=max(m, n),
        TALL=m >= n,
        BLOCK_K=max(16, triton.next_power_of_2(k)),
        BLOCK_R=32,
    )
    values = linalg_eigvalsh(gram).clamp_min(0).sqrt()
    if p == -2:
        return values[..., 0] / values[..., -1]
    return values[..., -1] / values[..., 0]


def bench_linalg_cond(batch, m, n, order):
    generator = torch.Generator().manual_seed(187)
    a = torch.randn((batch, m, n), generator=generator, dtype=torch.float32) * 0.05
    k = min(m, n)
    diag = torch.arange(k)
    a[:, diag, diag] += torch.linspace(0.5, 2.0, k)
    benchmark.compare_providers(
        f"linalg_cond(batch={batch}, m={m}, n={n}, p={order})",
        {
            "torch": lambda: torch.linalg.cond(a, p=order),
            "triton-riscv": lambda: _spectral_cond(a, order),
        },
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (393216, 3, 3, 2),
        (196608, 9, 4, -2),
        (98304, 6, 17, 2),
    ]:
        bench_linalg_cond(*shape)
