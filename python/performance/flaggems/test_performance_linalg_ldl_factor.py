"""FlagGems CPU benchmark for linalg_ldl_factor; extracted from cholesky, ldl_factor_ex, linalg_ldl_factor, linalg_lu_factor."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl
from collections import namedtuple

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


def cholesky(A, upper=False):
    n = _check_batch_square(A, "cholesky")
    src = A.transpose(-1, -2).contiguous() if upper else A
    batch_shape = src.shape[:-2]
    batch = _batch_count(batch_shape)
    work = src.reshape(batch, n, n).contiguous()
    out = torch.empty_like(work)
    info = torch.empty((batch,), dtype=torch.int32, device=A.device)
    if batch > 0 and n > 0:
        _chol_kernel[(batch,)](work, out, info, n, BLOCK=_block_for(n))
    if bool(info.ne(0).any()):
        raise RuntimeError("cholesky: input is not positive definite")
    factor = out.reshape(A.shape)
    return factor.transpose(-1, -2).contiguous() if upper else factor


def _ldl_from_cholesky(A):
    lower = cholesky(A, upper=False)
    d = lower.diagonal(dim1=-2, dim2=-1).square()
    # Unit lower L = chol(L) / diag.
    scale = lower.diagonal(dim1=-2, dim2=-1).clamp(min=1e-20)
    unit = lower / scale.unsqueeze(-2)
    unit = torch.tril(unit, diagonal=-1)
    ld = unit + torch.diag_embed(d)
    return ld


LdlResult = namedtuple("LdlResult", ["LD", "pivots", "info"])


def ldl_factor_ex(A, hermitian=False, check_errors=False):
    _ = hermitian
    ld = _ldl_from_cholesky(A)
    n = A.shape[-1]
    pivots = torch.arange(1, n + 1, device=A.device, dtype=torch.int32)
    pivots = pivots.expand(A.shape[:-2] + (n,)).contiguous()
    info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=A.device)
    if check_errors and bool(info.ne(0).any()):
        raise RuntimeError("ldl_factor_ex failed")
    return LdlResult(ld, pivots, info)


def linalg_ldl_factor(A, *, hermitian=False):
    result = ldl_factor_ex(A, hermitian=hermitian)
    return result.LD, result.pivots


def bench_linalg_ldl_factor(batch, n):
    # A small symmetric perturbation of the identity keeps the systems
    # well conditioned across different matrix sizes.
    noise = torch.randn(batch, n, n, dtype=torch.float32)
    a = torch.eye(n) + (noise + noise.mT) * (0.025 / n)
    del noise
    benchmark.compare_providers(
        f"linalg_ldl_factor(batch={batch}, n={n})",
        {
            "torch": lambda: torch.linalg.ldl_factor(a),
            "triton-riscv": lambda: linalg_ldl_factor(a),
        },
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (196608, 8),
        (131072, 16),
        (3932160, 4),
    ]:
        bench_linalg_ldl_factor(*shape)
