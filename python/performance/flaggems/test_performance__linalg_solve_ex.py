"""FlagGems CPU benchmark for _linalg_solve_ex; extracted from _linalg_solve_ex, linalg_lu_factor, linalg_lu_solve, linalg_solve_ex."""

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


def _block_for(n):
    block = 1
    while block < n:
        block *= 2
    return max(block, 1)


@triton.jit
def _lu_factor_kernel(A_ptr, LU_ptr, piv_ptr, info_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = (offs[:, None] < n) & (offs[None, :] < n)
    base = pid * n * n
    idx = offs[:, None] * n + offs[None, :]
    W = tl.load(A_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
    info = 0
    for k in range(BLOCK):
        active = k < n
        col = tl.sum(tl.where(offs[None, :] == k, W, 0.0), axis=1)
        score = tl.where((offs >= k) & (offs < n) & active, tl.abs(col), -1.0)
        _, p = tl.max(score, axis=0, return_indices=True)
        is_k = offs[:, None] == k
        is_p = offs[:, None] == p
        row_k = tl.sum(tl.where(is_k, W, 0.0), axis=0)
        row_p = tl.sum(tl.where(is_p, W, 0.0), axis=0)
        swapped = tl.where(is_p, row_k[None, :], tl.where(is_k, row_p[None, :], W))
        W = tl.where(active, swapped, W)
        tl.store(piv_ptr + pid * n + k, p + 1, mask=active)

        diag = tl.sum(tl.where(is_k & (offs[None, :] == k), W, 0.0))
        singular = active & (tl.abs(diag) <= 1.0e-20)
        info = tl.where(singular & (info == 0), k + 1, info)
        safe = tl.where(tl.abs(diag) > 1.0e-20, diag, 1.0)
        is_col = offs[None, :] == k
        colk = tl.sum(tl.where(is_col, W, 0.0), axis=1)
        below = offs > k
        new_col = tl.where(below, colk / safe, colk)
        W = tl.where(is_col & active, new_col[:, None], W)
        rowk = tl.sum(tl.where(is_k, W, 0.0), axis=0)
        update = new_col[:, None] * rowk[None, :]
        trail = (offs[:, None] > k) & (offs[None, :] > k) & mask
        W = tl.where(trail, W - update, W)
    tl.store(LU_ptr + base + idx, W, mask=mask)
    tl.store(info_ptr + pid, info)


def lu_factor(A):
    n = _check_batch_square(A, "lu_factor")
    batch_shape = A.shape[:-2]
    batch = _batch_count(batch_shape)
    work = A.reshape(batch, n, n).contiguous()
    lu = torch.empty_like(work)
    pivots = torch.empty((batch, n), dtype=torch.int32, device=A.device)
    info = torch.empty((batch,), dtype=torch.int32, device=A.device)
    if batch == 0 or n == 0:
        return (
            lu.reshape(A.shape),
            pivots.reshape(batch_shape + (n,)),
            info.reshape(batch_shape),
        )
    block = _block_for(n)
    _lu_factor_kernel[(batch,)](work, lu, pivots, info, n, BLOCK=block)
    return (
        lu.reshape(A.shape),
        pivots.reshape(batch_shape + (n,)).to(torch.int64),
        info.reshape(batch_shape),
    )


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


@triton.jit
def _lu_solve_kernel(LU_ptr, X_ptr, n, nrhs, BLOCK: tl.constexpr, NRHS: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, NRHS)
    mask_a = (rows[:, None] < n) & (rows[None, :] < n)
    mask_x = (rows[:, None] < n) & (cols[None, :] < nrhs)
    a_idx = rows[:, None] * n + rows[None, :]
    x_idx = rows[:, None] * nrhs + cols[None, :]
    base_a = pid * n * n
    base_x = pid * n * nrhs
    LU = tl.load(LU_ptr + base_a + a_idx, mask=mask_a, other=0.0).to(tl.float32)
    X = tl.load(X_ptr + base_x + x_idx, mask=mask_x, other=0.0).to(tl.float32)
    # Unit lower L occupies the strict lower triangle. U occupies the upper triangle.
    for i in range(BLOCK):
        active = i < n
        row = tl.sum(tl.where(rows[:, None] == i, LU, 0.0), axis=0)
        dots = tl.sum(tl.where((rows < i)[:, None], row[:, None] * X, 0.0), axis=0)
        xi = tl.sum(tl.where(rows[:, None] == i, X, 0.0), axis=0)
        xi = tl.where(active, xi - dots, xi)
        X = tl.where((rows[:, None] == i) & active, xi[None, :], X)
    for rev in range(BLOCK):
        i = BLOCK - 1 - rev
        active = i < n
        row = tl.sum(tl.where(rows[:, None] == i, LU, 0.0), axis=0)
        diag = tl.sum(tl.where(rows == i, row, 0.0))
        safe = tl.where(tl.abs(diag) > 1.0e-20, diag, 1.0)
        dots = tl.sum(tl.where((rows > i)[:, None], row[:, None] * X, 0.0), axis=0)
        xi = tl.sum(tl.where(rows[:, None] == i, X, 0.0), axis=0)
        xi = tl.where(active, (xi - dots) / safe, xi)
        X = tl.where((rows[:, None] == i) & active, xi[None, :], X)
    tl.store(X_ptr + base_x + x_idx, X, mask=mask_x)


def lu_solve(LU, pivots, B):
    n = LU.shape[-1]
    vector = B.ndim == LU.ndim - 1 and B.shape[-1] == n
    if vector:
        nrhs = 1
    elif B.ndim == LU.ndim and B.shape[-2] == n:
        nrhs = B.shape[-1]
    else:
        raise RuntimeError("lu_solve: B is incompatible with LU")
    batch_shape = LU.shape[:-2]
    batch = _batch_count(batch_shape)
    if vector:
        rhs = B.reshape(batch, n, 1).contiguous()
        squeeze = True
    else:
        rhs = B.reshape(batch, n, nrhs).contiguous()
        squeeze = False
    lu = LU.reshape(batch, n, n).contiguous()
    piv = pivots.reshape(batch, n).to(torch.int32).contiguous()
    X = rhs.clone()
    block = _block_for(n)
    nrhs_block = _block_for(nrhs)
    if batch > 0 and n > 0:
        _apply_pivots_kernel[(batch,)](X, piv, n, nrhs, BLOCK=block, NRHS=nrhs_block)
        _lu_solve_kernel[(batch,)](lu, X, n, nrhs, BLOCK=block, NRHS=nrhs_block)
    if squeeze:
        return X.reshape(B.shape)
    return X.reshape(B.shape)


SolveExResult = namedtuple("SolveExResult", ["result", "info"])


def linalg_solve_ex(A, B, *, check_errors=False):
    lu, pivots, info = lu_factor(A)
    result = lu_solve(lu, pivots, B)
    if check_errors and bool(info.ne(0).any()):
        raise RuntimeError("linalg_solve_ex: singular matrix")
    return SolveExResult(result, info)


def _linalg_solve_ex(A, B):
    return linalg_solve_ex(A, B)


def bench__linalg_solve_ex(batch, n):
    # A small symmetric perturbation of the identity keeps the systems
    # well conditioned across different matrix sizes.
    noise = torch.randn(batch, n, n, dtype=torch.float32)
    a = torch.eye(n) + (noise + noise.mT) * (0.025 / n)
    del noise
    b = torch.randn(batch, n, n, dtype=torch.float32)
    benchmark.compare_providers(
        f"_linalg_solve_ex(batch={batch}, n={n})",
        {
            "torch": lambda: torch.linalg.solve_ex(a, b),
            "triton-riscv": lambda: _linalg_solve_ex(a, b),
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
        bench__linalg_solve_ex(*shape)
