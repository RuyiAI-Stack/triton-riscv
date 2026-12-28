"""FlagGems CPU benchmark for linalg_cholesky_ex; extracted from cholesky, linalg_cholesky_ex, linalg_lu_factor."""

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


CholeskyExResult = namedtuple("CholeskyExResult", ["L", "info"])


@triton.jit
def _chol_kernel(A_ptr, L_ptr, info_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = (offs[:, None] < n) & (offs[None, :] < n)
    base = pid * n * n
    idx = offs[:, None] * n + offs[None, :]
    W = tl.load(A_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
    info = 0
    for j in range(BLOCK):
        active = j < n
        rowj = tl.sum(tl.where(offs[:, None] == j, W, 0.0), axis=0)
        dots_jj = tl.sum(tl.where(offs < j, rowj * rowj, 0.0))
        ajj = tl.sum(tl.where(offs == j, rowj, 0.0))
        pivot = ajj - dots_jj
        bad = active & (pivot <= 1.0e-20)
        info = tl.where(bad & (info == 0), j + 1, info)
        ljj = tl.sqrt(tl.maximum(pivot, 0.0))
        W = tl.where((offs[:, None] == j) & (offs[None, :] == j) & active, ljj, W)
        left = offs[None, :] < j
        dots = tl.sum(tl.where(left, W * rowj[None, :], 0.0), axis=1)
        coli = tl.sum(tl.where(offs[None, :] == j, W, 0.0), axis=1)
        safe = tl.where(ljj > 1.0e-20, ljj, 1.0)
        lij = (coli - dots) / safe
        write = (offs[:, None] > j) & (offs[None, :] == j) & active & (~bad)
        W = tl.where(write, lij[:, None], W)
    W = tl.where(offs[None, :] > offs[:, None], 0.0, W)
    tl.store(L_ptr + base + idx, tl.where(mask, W, 0.0), mask=mask)
    tl.store(info_ptr + pid, info)


def _block_for(n):
    block = 1
    while block < n:
        block *= 2
    return max(block, 1)


def linalg_cholesky_ex(A, upper=False, check_errors=False):
    n = _check_batch_square(A, "linalg_cholesky_ex")
    src = A.transpose(-1, -2).contiguous() if upper else A
    batch_shape = A.shape[:-2]
    batch = _batch_count(batch_shape)
    work = src.reshape(batch, n, n).contiguous()
    out = torch.empty_like(work)
    info = torch.zeros((batch,), dtype=torch.int32, device=A.device)
    if batch > 0 and n > 0:
        _chol_kernel[(batch,)](work, out, info, n, BLOCK=_block_for(n))
    factor = out.reshape(A.shape)
    if upper:
        factor = factor.transpose(-1, -2).contiguous()
    info = info.reshape(batch_shape)
    if check_errors and bool(info.ne(0).any()):
        raise RuntimeError("linalg_cholesky_ex: factorization failed")
    return CholeskyExResult(factor, info)


def bench_linalg_cholesky_ex(batch, n):
    # A small symmetric perturbation of the identity keeps the systems
    # well conditioned across different matrix sizes.
    noise = torch.randn(batch, n, n, dtype=torch.float32)
    a = torch.eye(n) + (noise + noise.mT) * (0.025 / n)
    del noise
    benchmark.compare_providers(
        f"linalg_cholesky_ex(batch={batch}, n={n})",
        {
            "torch": lambda: torch.linalg.cholesky_ex(a),
            "triton-riscv": lambda: linalg_cholesky_ex(a),
        },
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (786432, 8),
        (262144, 16),
        (147456, 24),
    ]:
        bench_linalg_cholesky_ex(*shape)
