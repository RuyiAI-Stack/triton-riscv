"""FlagGems CPU benchmark for _sparse_addmm; extracted from _sparse_addmm, addmm."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_SPARSE_ADDMM_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


def _to_csr(mat1):
    if mat1.layout == torch.sparse_csr:
        return mat1
    if mat1.layout in (torch.sparse_coo, torch.sparse_csc):
        return mat1.to_sparse_csr()
    if mat1.layout in (torch.sparse_bsr, torch.sparse_bsc):
        # ``to_sparse_csr`` only accepts CSR/CSC sources; BSR/BSC go through
        # COO, which both layouts can produce.
        return mat1.to_sparse().to_sparse_csr()
    raise RuntimeError(
        f"_sparse_addmm: Expected mat1 to have a sparse layout, but got {mat1.layout}"
    )


def _bias_strides(self, M, N):
    """Return (stride_m, stride_n) implementing addmm's bias broadcasting."""
    if self.numel() == 1:
        return 0, 0
    if self.dim() == 1 and self.shape[0] == N:
        return 0, self.stride(0)
    if self.shape != (M, N):
        self = self.broadcast_to((M, N))
    return self.stride(0), self.stride(1)


@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_kernel(
    a_ptr,
    b_ptr,
    i_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    if IS_FP64:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=(offs_am[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_bn[None, :] < N),
            other=0.0,
        )
        if IS_FP64:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        accumulator += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    i_ptrs = i_ptr + stride_im * offs_cm[:, None] + stride_in * offs_cn[None, :]
    bias = tl.load(i_ptrs, mask=c_mask, other=0.0)

    accumulator = accumulator * alpha + bias * beta
    c = accumulator.to(bias.dtype)
    tl.store(c_ptrs, c, mask=c_mask)


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    M, K = mat1.shape
    _, N = mat2.shape

    mat1 = mat1.contiguous()
    out = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    bias = bias.broadcast_to(out.shape)

    BLOCK_SIZE_M = 32
    BLOCK_SIZE_N = 32
    BLOCK_SIZE_K = 32

    grid = (
        triton.cdiv(M, BLOCK_SIZE_M),
        triton.cdiv(N, BLOCK_SIZE_N),
    )

    addmm_kernel[grid](
        mat1,
        mat2,
        bias,
        out,
        alpha,
        beta,
        M,
        N,
        K,
        mat1.stride(0),
        mat1.stride(1),
        mat2.stride(0),
        mat2.stride(1),
        bias.stride(0),
        bias.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        IS_FP64=mat1.dtype == torch.float64,
    )
    return out


@triton.jit(do_not_specialize=["alpha", "beta"])
def _sparse_addmm_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    mat2_ptr,
    self_ptr,
    out_ptr,
    alpha,
    beta,
    N,
    stride_mat2_k,
    stride_mat2_n,
    stride_self_m,
    stride_self_n,
    stride_out_m,
    stride_out_n,
    HAS_SPARSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per (row, column block) of the dense output."""
    row = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    col_off = rn.to(tl.int64) * stride_mat2_n

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_N,), dtype=acc_dtype)

    if HAS_SPARSE:
        start = tl.load(crow_ptr + row64).to(tl.int64)
        end = tl.load(crow_ptr + row64 + 1).to(tl.int64)
        for e in range(start, end):
            c = tl.load(col_ptr + e).to(tl.int64)
            v = tl.load(val_ptr + e).to(acc_dtype)
            b = tl.load(
                mat2_ptr + c * stride_mat2_k + col_off,
                mask=rmask,
                other=0.0,
            ).to(acc_dtype)
            acc += b * v
        # alpha/beta scale unconditionally (scaling zeros stays zero): a
        # runtime-scalar ``if`` in this kernel corrupts memory on the CPU
        # backend, and the branchless epilogue matches aten's arithmetic.
        acc = acc * alpha

    if HAS_BIAS:
        bias = tl.load(
            self_ptr + row64 * stride_self_m + rn.to(tl.int64) * stride_self_n,
            mask=rmask,
            other=0.0,
        ).to(acc_dtype)
        acc = acc + bias * beta

    cos = row64 * stride_out_m + rn.to(tl.int64) * stride_out_n
    tl.store(out_ptr + cos, acc.to(out_ptr.dtype.element_ty), mask=rmask)


def _sparse_addmm_impl(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    """Dense ``beta * self + alpha * (mat1 @ mat2)`` with a sparse mat1."""
    if self.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_addmm: Expected self to have strided layout, "
            f"but got {self.layout}"
        )
    # Dense mat1 falls back to the general dense addmm path, exactly like
    # aten (the Triton kernel only covers the sparse x strided product).
    if mat1.layout == torch.strided:
        return addmm(self, mat1, mat2, beta=beta, alpha=alpha)
    if mat2.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat2 to have strided layout, "
            f"but got {mat2.layout}"
        )

    if mat1.dim() != 2:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat1 to be a 2-D matrix, "
            f"but got {mat1.dim()}-D tensor"
        )
    if mat2.dim() != 2:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat2 to be a 2-D matrix, "
            f"but got {mat2.dim()}-D tensor"
        )
    if mat1.dense_dim() != 0:
        raise RuntimeError("_sparse_addmm: Expected non-hybrid mat1 tensor")

    if mat1.dtype not in _SPARSE_ADDMM_DTYPES:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat1 to be floating-point, but got {mat1.dtype}"
        )
    if mat1.dtype != self.dtype or mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"_sparse_addmm: Expected all inputs to have the same dtype, "
            f"but got self={self.dtype}, mat1={mat1.dtype}, mat2={mat2.dtype}"
        )

    M, K = mat1.shape
    if mat2.shape[0] != K:
        raise RuntimeError("_sparse_addmm: mat1 and mat2 shapes cannot be multiplied")
    N = mat2.shape[1]

    out = torch.empty((M, N), dtype=mat2.dtype, device=mat2.device)
    if M == 0 or N == 0:
        return out

    csr = _to_csr(mat1)
    crow = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()
    nnz = val.numel()

    has_sparse = bool(alpha != 0.0 and K != 0 and nnz != 0)
    has_bias = bool(beta != 0.0)

    if not has_sparse and not has_bias:
        return torch.zeros((M, N), dtype=mat2.dtype, device=mat2.device)

    stride_self_m, stride_self_n = _bias_strides(self, M, N)
    if not has_bias:
        stride_self_m, stride_self_n = 0, 0

    block_n = min(triton.next_power_of_2(N), 256)
    grid = (M, triton.cdiv(N, block_n))
    _sparse_addmm_kernel[grid](
        crow,
        col,
        val,
        mat2,
        self,
        out,
        alpha,
        beta,
        N,
        mat2.stride(0),
        mat2.stride(1),
        stride_self_m,
        stride_self_n,
        out.stride(0),
        out.stride(1),
        HAS_SPARSE=has_sparse,
        HAS_BIAS=has_bias,
        IS_FP64=mat2.dtype == torch.float64,
        BLOCK_N=block_n,
    )
    return out


def _unbroadcast(grad, shape):
    """Sum ``grad`` down to ``shape``, undoing addmm's bias broadcast."""
    if grad.shape == shape:
        return grad
    while grad.dim() > len(shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad


def _sparse_mat1_grad(mat1, dense, alpha):
    """Sample ``alpha * dense`` at mat1's stored pattern, keeping its layout.

    ``dense`` is ``grad_output @ mat2.T`` in mat1's logical coordinates.
    CSR/CSC/COO inputs are served; anything else (dense handled earlier,
    BSR/BSC unsupported by the upstream backward too) raises.
    """
    if mat1.layout is torch.sparse_coo:
        # Coalesced COO indices and its CSR conversion share row-major order.
        pattern = mat1 if mat1.is_coalesced() else mat1.coalesce()
        idx = pattern.indices()
        values = alpha * dense[idx[0], idx[1]]
        return torch.sparse_coo_tensor(
            idx,
            values,
            size=mat1.shape,
            dtype=mat1.dtype,
            device=mat1.device,
            is_coalesced=True,
        )
    if mat1.layout is torch.sparse_csr:
        crow = mat1.crow_indices()
        col = mat1.col_indices()
        rows = torch.repeat_interleave(
            torch.arange(mat1.shape[0], device=mat1.device),
            crow.diff().to(torch.int64),
        )
        values = alpha * dense[rows, col]
        return torch.sparse_csr_tensor(
            crow,
            col,
            values,
            size=mat1.shape,
            dtype=mat1.dtype,
            device=mat1.device,
        )
    if mat1.layout is torch.sparse_csc:
        # CSC stores column ``j`` contiguously; the entry's row comes from
        # ``row_indices``, its column from the ``ccol`` segment it sits in.
        ccol = mat1.ccol_indices()
        row = mat1.row_indices()
        cols = torch.repeat_interleave(
            torch.arange(mat1.shape[1], device=mat1.device),
            ccol.diff().to(torch.int64),
        )
        values = alpha * dense[row, cols]
        return torch.sparse_csc_tensor(
            ccol,
            row,
            values,
            size=mat1.shape,
            dtype=mat1.dtype,
            device=mat1.device,
        )
    raise RuntimeError(
        f"_sparse_addmm backward: mat1 must be CSR, CSC or COO, but got {mat1.layout}"
    )


def _sparse_addmm_backward(
    grad_output, self, mat1, mat2, *, beta=1.0, alpha=1.0, needs_input_grad=None
):
    """First-order gradients of ``beta * self + alpha * (mat1 @ mat2)``.

    Returns ``(grad_self, grad_mat1, grad_mat2)`` in ATen argument order; an
    entry is ``None`` when its ``needs_input_grad`` flag is false.  ``mat1``
    keeps its own sparse layout (CSR/CSC/COO), indices and values, so the
    sparse gradient is sampled at its stored pattern instead of being
    densified.
    """
    if needs_input_grad is None:
        needs_input_grad = (True, True, True)
    grad_self = (
        _unbroadcast(beta * grad_output, self.shape) if needs_input_grad[0] else None
    )
    if mat1.layout == torch.strided:
        # Dense mat1 (the addmm fallback): the plain addmm gradients.
        grad_mat1 = alpha * (grad_output @ mat2.t()) if needs_input_grad[1] else None
        grad_mat2 = alpha * (mat1.t() @ grad_output) if needs_input_grad[2] else None
        return grad_self, grad_mat1, grad_mat2
    grad_mat1 = None
    grad_mat2 = None
    if needs_input_grad[1]:
        grad_mat1 = _sparse_mat1_grad(mat1, grad_output @ mat2.t(), alpha)
    if needs_input_grad[2]:
        grad_mat2 = alpha * (mat1.t() @ grad_output)
    return grad_self, grad_mat1, grad_mat2


class _SparseAddmmFunction(torch.autograd.Function):
    """Autograd bridge for ``_sparse_addmm``'s engine-derived gradient.

    ATen declares no ``_sparse_addmm_backward`` schema and keeps the
    engine-generated ``SparseAddmmBackward0`` formula; the bridge mirrors
    that formula in ``_sparse_addmm_backward`` (plain torch ops) so
    grad-enabled calls stay differentiable while inference keeps the plain
    forward.
    """

    @staticmethod
    def forward(ctx, self, mat1, mat2, beta, alpha):
        ctx.save_for_backward(self, mat1, mat2)
        ctx.beta = beta
        ctx.alpha = alpha
        return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        self, mat1, mat2 = ctx.saved_tensors
        grad_self, grad_mat1, grad_mat2 = _sparse_addmm_backward(
            grad_output,
            self,
            mat1,
            mat2,
            beta=ctx.beta,
            alpha=ctx.alpha,
            needs_input_grad=ctx.needs_input_grad,
        )
        return grad_self, grad_mat1, grad_mat2, None, None


def _sparse_addmm(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    """Differentiable ``_sparse_addmm`` entry.

    Grad-enabled calls with a differentiable input route through the
    ``_SparseAddmmFunction`` bridge; everything else stays on the plain
    forward.
    """
    if torch.is_grad_enabled() and (
        self.requires_grad or mat1.requires_grad or mat2.requires_grad
    ):
        return _SparseAddmmFunction.apply(self, mat1, mat2, beta, alpha)
    return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)


def _make_csr(rows, cols, degree):
    # Sorted, distinct column indices in every row, with the pattern shifted
    # between rows to spread the reads across the right operand.
    crow = torch.arange(rows + 1, dtype=torch.int64) * degree
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    offsets = torch.arange(degree, dtype=torch.int64) * 17
    indices = ((row * 13 + offsets) % cols).sort(dim=1).values
    values = torch.randint(1, 4, (rows * degree,), dtype=torch.float32)
    return torch.sparse_csr_tensor(crow, indices.reshape(-1), values, size=(rows, cols))


def bench__sparse_addmm(m, k, n, degree):
    a = _make_csr(m, k, degree).to_sparse_coo().coalesce()
    b = torch.randint(-2, 3, (k, n), dtype=torch.float32)
    bias = torch.randint(-2, 3, (m, n), dtype=torch.float32)
    benchmark.compare_providers(
        f"_sparse_addmm(m={m}, k={k}, n={n}, degree={degree})",
        {
            "torch": lambda: torch.ops.aten._sparse_addmm(bias, a, b),
            "triton-riscv": lambda: _sparse_addmm(bias, a, b),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (16384, 8192, 512, 256),
        (8192, 16384, 1024, 384),
        (32768, 4096, 256, 256),
    ]:
        bench__sparse_addmm(*shape)
