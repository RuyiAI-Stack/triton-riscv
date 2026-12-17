"""FlagGems CPU benchmark for linalg_eigh; extracted from linalg_eigh, linalg_lu_factor."""

import sys
from pathlib import Path
import torch
from collections import namedtuple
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


def bench_linalg_eigh(batch, n):
    a = torch.randn(batch, n, n, dtype=torch.float32)
    a = 0.5 * (a + a.mT)

    def check_eigenpairs(actual, expected):
        vals, vectors = actual
        torch.testing.assert_close(vals, expected.eigenvalues, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            a @ vectors, vectors * vals.unsqueeze(-2), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            vectors.mT @ vectors, torch.eye(n).expand_as(a), rtol=1e-4, atol=1e-4
        )

    benchmark.compare_providers(
        f"linalg_eigh(batch={batch}, n={n})",
        {
            "torch": lambda: torch.linalg.eigh(a),
            "triton-riscv": lambda: linalg_eigh(a),
        },
        check=check_eigenpairs,
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (786432, 2),
        (524288, 3),
        (393216, 4),
    ]:
        bench_linalg_eigh(*shape)
