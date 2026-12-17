"""FlagGems CPU benchmark for linalg_lstsq; extracted from linalg_eigh, linalg_eigvalsh, linalg_lstsq, linalg_lu_factor, linalg_pinv, mm."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl
from collections import namedtuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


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


def linalg_pinv(A, *, atol=None, rtol=None, hermitian=False):
    _ = hermitian
    if A.shape[-1] > A.shape[-2]:
        return linalg_pinv(A.transpose(-1, -2), atol=atol, rtol=rtol).transpose(-1, -2)
    gram = _batched_mm(A.transpose(-1, -2), A)
    evals, vecs = linalg_eigh(gram)
    evals = evals.clamp(min=0)
    sv = torch.sqrt(evals)
    if rtol is None and atol is None:
        tol = sv[..., -1] * max(A.shape[-2:]) * torch.finfo(A.dtype).eps
    else:
        tol = torch.zeros(sv.shape[:-1], dtype=sv.dtype, device=sv.device)
        if rtol is not None:
            tol = tol + rtol * sv[..., -1]
        if atol is not None:
            tol = tol + atol
    inv_eig = torch.where(
        sv > tol.unsqueeze(-1), 1.0 / evals.clamp(min=1e-20), torch.zeros_like(evals)
    )
    scaled = vecs * inv_eig.unsqueeze(-2)
    return _batched_mm(_batched_mm(scaled, vecs.transpose(-1, -2)), A.transpose(-1, -2))


def linalg_eigvalsh(A, UPLO="L"):
    return linalg_eigh(A, UPLO).eigenvalues


def _singular_values(A):
    gram = _batched_mm(A.transpose(-1, -2), A)
    evals = linalg_eigvalsh(gram).clamp(min=0)
    return torch.sqrt(evals)


def linalg_lstsq(A, B, rcond=None, driver=None):
    _ = driver
    x = linalg_pinv(A, rtol=1e-5 if rcond is None else rcond)
    # pinv is n x m, B is m x k or m
    if B.ndim == A.ndim - 1:
        sol = _batched_mm(x, B.unsqueeze(-1)).squeeze(-1)
    else:
        sol = _batched_mm(x, B)
    sv = _singular_values(A)
    rank = int((sv > (1e-5 if rcond is None else rcond) * sv[..., -1:]).sum().item())
    return namedtuple("Lstsq", ["solution", "residuals", "rank", "singular_values"])(
        sol, torch.empty(0, device=A.device), rank, sv
    )


def bench_linalg_lstsq(n, rhs):
    noise = torch.randn(n, n, dtype=torch.float32)
    a = torch.eye(n) + (noise + noise.T) * (0.1 / n)
    b = torch.randn(n, rhs, dtype=torch.float32)
    benchmark.compare_providers(
        f"linalg_lstsq(n={n}, rhs={rhs})",
        {
            "torch": lambda: (
                torch.linalg.lstsq(a, b, rcond=1e-5, driver="gels").solution
            ),
            "triton-riscv": lambda: linalg_lstsq(a, b, rcond=1e-5).solution,
        },
        rtol=1e-4,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (8, 16777216),
        (16, 8388608),
        (32, 4194304),
    ]:
        bench_linalg_lstsq(*shape)
