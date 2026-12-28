"""FlagGems CPU benchmark for linalg_matrix_power; extracted from inverse, linalg_lu_factor, linalg_lu_solve, linalg_matrix_power, matrix_power, mm."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _eye_like_batch(A):
    n = A.shape[-1]
    eye = torch.eye(n, dtype=A.dtype, device=A.device)
    return eye.expand(A.shape).contiguous()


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


def inverse(A):
    n = _check_batch_square(A, "inverse")
    eye = torch.eye(n, dtype=A.dtype, device=A.device).expand(A.shape).contiguous()
    lu, pivots, info = lu_factor(A)
    if bool(info.ne(0).any()):
        raise RuntimeError("inverse: matrix is singular")
    return lu_solve(lu, pivots, eye)


def is_syrk_transpose_pair(a, b):
    try:
        same_ptr = a.data_ptr() == b.data_ptr()
    except (RuntimeError, TypeError):
        same_ptr = False
    return (
        a.ndim == 2
        and b.ndim == 2
        and a.shape[0] == b.shape[1]
        and a.shape[1] == b.shape[0]
        and a.stride(0) == b.stride(1)
        and a.stride(1) == b.stride(0)
        and a.storage_offset() == b.storage_offset()
        and same_ptr
    )


_ordered_datatypes = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
]


def get_higher_dtype(a, b):
    if a is b:
        return a
    assert a in _ordered_datatypes
    assert b in _ordered_datatypes
    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@triton.jit
def mm_kernel_general(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    # matrix multiplication
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    # do matrix multiplication
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N).to(tl.int64)
    rm = rm.to(tl.int64)
    rn = rn.to(tl.int64)
    prev_mul = prev_multiple_of(K, BLOCK_K)

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, prev_mul, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int64)
        a = tl.load(A + (ram[:, None] * stride_am + rk[None, :] * stride_ak))
        b = tl.load(B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn))
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        if IS_FP64:
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # loop peeling
    rk = (prev_mul + tl.arange(0, BLOCK_K)).to(tl.int64)
    mask_k = rk < K
    a = tl.load(
        A + (ram[:, None] * stride_am + rk[None, :] * stride_ak),
        mask=mask_k[None, :],
        other=0.0,
    )
    b = tl.load(
        B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn),
        mask=mask_k[:, None],
        other=0.0,
    )
    if a.dtype != b.dtype:
        a = a.to(C.dtype.element_ty)
        b = b.to(C.dtype.element_ty)
    if IS_FP64:
        acc += tl.dot(a, b, allow_tf32=False)
    else:
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    acc = acc.to(C.dtype.element_ty)
    # rematerialize rm and rn to save registers
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    # handles write-back with reduction-splitting
    tl.store(C, acc, mask=mask)


def general_mm(a, b, c, M, N, K):
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 32

    def grid(META):
        return (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)

    mm_kernel_general[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        GROUP_M=8,
        IS_FP64=a.dtype == torch.float64,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    return c


@triton.jit
def mm_kernel_syrk(
    A,
    C,
    M,
    K,
    stride_am,
    stride_ak,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)

    # Packed lower-triangular launch domain:
    pid_f = pid.to(tl.float32)
    pid_m = tl.floor((tl.sqrt(8.0 * pid_f + 1.0) - 1.0) / 2.0).to(tl.int32)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_m = tl.where(tri_start > pid, pid_m - 1, pid_m)
    next_tri_start = (pid_m + 1) * (pid_m + 2) // 2
    pid_m = tl.where(next_tri_start <= pid, pid_m + 1, pid_m)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_n = pid - tri_start

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
    ran = tl.max_contiguous(tl.multiple_of(rn % M, BLOCK_M), BLOCK_M).to(tl.int64)
    rm = rm.to(tl.int64)
    rn = rn.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_k = rk < K
        a = tl.load(
            A + (ram[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            A + (rk[:, None] * stride_ak + ran[None, :] * stride_am),
            mask=mask_k[:, None],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    out = acc.to(C.dtype.element_ty)
    c_ptr = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < M)[None, :]
    tl.store(c_ptr, out, mask=mask)

    if pid_m > pid_n:
        c_t_ptr = C + (rn[:, None] * stride_cm + rm[None, :] * stride_cn)
        mask_t = (rn < M)[:, None] & (rm < M)[None, :]
        tl.store(c_t_ptr, tl.trans(out), mask=mask_t)


def syrk_mm(a, c, M, K):
    BLOCK_M = 128
    BLOCK_K = 32

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_M"])
            * (triton.cdiv(M, META["BLOCK_M"]) + 1)
            // 2,
        )

    mm_kernel_syrk[grid](
        a,
        c,
        M,
        K,
        a.stride(0),
        a.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
    )
    return c


def mm(a, b):
    device = a.device
    if is_syrk_transpose_pair(a, b):
        M, K = a.shape
        c = torch.empty((M, M), device=device, dtype=a.dtype)
        return syrk_mm(a, c, M, K)
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    return general_mm(a, b, c, M, N, K)


def _batched_mm(a, b):

    if a.ndim == 2 and b.ndim == 2:
        return mm(a, b)
    if b.ndim == 2:
        b = b.expand(a.shape[0], *b.shape)
    if a.ndim == 2:
        a = a.expand(b.shape[0], *a.shape)
    batch = a.reshape(-1, a.shape[-2], a.shape[-1])
    rhs = b.reshape(-1, b.shape[-2], b.shape[-1])
    if rhs.shape[0] == 1 and batch.shape[0] != 1:
        rhs = rhs.expand(batch.shape[0], -1, -1)
    if batch.shape[0] == 1 and rhs.shape[0] != 1:
        batch = batch.expand(rhs.shape[0], -1, -1)
    out = torch.empty(
        batch.shape[0],
        batch.shape[1],
        rhs.shape[-1],
        dtype=a.dtype,
        device=a.device,
    )
    for i in range(batch.shape[0]):
        out[i] = mm(batch[i], rhs[i])
    return out.reshape(a.shape[:-1] + (rhs.shape[-1],))


def matrix_power(A, n):
    if n == 0:
        return _eye_like_batch(A)
    base = inverse(A) if n < 0 else A
    exp = abs(int(n))
    result = None
    while exp:
        if exp & 1:
            result = base if result is None else _batched_mm(result, base)
        if exp > 1:
            base = _batched_mm(base, base)
        exp >>= 1
    return result


def linalg_matrix_power(A, n):
    return matrix_power(A, n)


def bench_linalg_matrix_power(n, exponent):
    a = torch.randn(n, n, dtype=torch.float32) / n**0.5
    benchmark.compare_providers(
        f"linalg_matrix_power(n={n}, exponent={exponent})",
        {
            "torch": lambda: torch.linalg.matrix_power(a, exponent),
            "triton-riscv": lambda: linalg_matrix_power(a, exponent),
        },
        rtol=1e-3,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (4608, 2),
        (4096, 3),
        (3840, 4),
    ]:
        bench_linalg_matrix_power(*shape)
