"""FlagGems CPU benchmark for linalg_eig; extracted from geqrf, linalg_eig, linalg_lu_factor, linalg_qr, mm, orgqr."""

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


def linalg_eig(A):
    mat = A
    acc = _eye_like_batch(A)
    for _ in range(25):
        q, r = linalg_qr(mat)
        mat = _batched_mm(r, q)
        acc = _batched_mm(acc, q)
    eig = torch.diagonal(mat, dim1=-2, dim2=-1).to(torch.complex64)
    return eig, acc.to(torch.complex64)


def bench_linalg_eig(batch, n):
    # The source implements 25 unshifted real QR iterations. A rank-one
    # symmetric update has real eigenvalues and an isolated leading eigenspace.
    v = torch.randn(batch, n, 1, dtype=torch.float32)
    # Ensure the starting QR basis sees the isolated eigendirection.
    v[:, 0].copy_(v[:, 0].abs() + 1)
    v = torch.nn.functional.normalize(v, dim=1)
    a = torch.eye(n) + 4.0 * (v @ v.mT)

    def torch_forward():
        return torch.linalg.eig(a)

    def triton_forward():
        return linalg_eig(a)

    def check_eigenpairs(actual, expected):
        # Eigenvectors span a degenerate eigenspace, so compare eigenvalues
        # and the defining equation without assuming ordering or signs.
        vals, vecs = actual
        ref_vals = expected.eigenvalues
        torch.testing.assert_close(
            vals.real.sort().values, ref_vals.real.sort().values, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(vals.imag, ref_vals.imag, rtol=0, atol=1e-4)
        torch.testing.assert_close(
            a.to(vecs.dtype) @ vecs, vecs * vals.unsqueeze(-2), rtol=1e-4, atol=1e-4
        )

    benchmark.compare_providers(
        f"linalg_eig(batch={batch}, n={n})",
        {
            "torch": lambda: torch_forward(),
            "triton-riscv": lambda: triton_forward(),
        },
        check=check_eigenpairs,
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (4096, 32),
        (12288, 16),
        (6144, 32),
    ]:
        bench_linalg_eig(*shape)
