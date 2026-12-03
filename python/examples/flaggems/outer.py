"""Triton implementation of the FlagGems outer product (rank-1 update).

Ported from upstream FlagGems fused/outer.py.

    out[i, j] = inp[i] * weight[j]

The upstream op composes two Gems kernels (``mul`` for the broadcast
product, ``mv`` twice for the VJP).  This port keeps the composition but
inlines all three stages as standalone kernels so the module stays
one-file-per-op:

  forward:  out = inp[:, None] * weight[None, :]      (one tile kernel)
  backward: grad_inp   = out_grad @ weight            (row reduction)
            grad_weight = out_grad.t() @ inp          (column reduction)

Both operands must be 1-D; a rank violation raises AssertionError before
any launch, matching upstream.  Arithmetic and accumulation run in
float32 for fp16/fp32 inputs (an fp16 x fp16 product is exact in fp32, so
results round exactly once on store) and in float64 when the promoted
result dtype is float64, so double-precision inputs keep their precision
end to end.

Porting notes (repo conventions):
  - @libentry stripped (plain @triton.jit); no torch device context manager.
  - no autotune: fixed 64x64 forward tiles / 64-wide reduction chunks.
  - ger.py keeps the aten-facing out=/fp8/complex surface; this module is
    the standalone FlagGems-facing entry and does not re-export it.
"""

import torch
import triton
import triton.language as tl

_BLOCK_M = 64
_BLOCK_N = 64


def _compute_dtype(dtype):
    """Kernel compute/accumulation dtype: fp64 results fold in fp64."""
    return tl.float64 if dtype == torch.float64 else tl.float32


@triton.jit
def _outer_kernel(
    a_ptr,
    b_ptr,
    o_ptr,
    M,
    N,
    sa,
    sb,
    so_m,
    so_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a = tl.load(a_ptr + offs_m * sa, mask=mask_m, other=0.0).to(DTYPE)
    b = tl.load(b_ptr + offs_n * sb, mask=mask_n, other=0.0).to(DTYPE)
    prod = a[:, None] * b[None, :]
    tl.store(
        o_ptr + offs_m[:, None] * so_m + offs_n[None, :] * so_n,
        prod,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _outer_grad_inp_kernel(
    grad_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
):
    # grad_inp[m] = sum_n out_grad[m, n] * weight[n]; one row-block per
    # program, DTYPE accumulation over BLOCK_N chunks of the inner axis.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    acc = tl.zeros((BLOCK_M,), dtype=DTYPE)
    for off in range(0, N, BLOCK_N):
        offs_n = off + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        grad = tl.load(
            grad_ptr + offs_m[:, None] * N + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(DTYPE)
        b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(DTYPE)
        acc += tl.sum(grad * b[None, :], axis=1)
    tl.store(out_ptr + offs_m, acc, mask=mask_m)


@triton.jit
def _outer_grad_weight_kernel(
    grad_ptr,
    a_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DTYPE: tl.constexpr,
):
    # grad_weight[n] = sum_m out_grad[m, n] * inp[m]; one column-block per
    # program, DTYPE accumulation over BLOCK_M chunks of the inner axis.
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=DTYPE)
    for off in range(0, M, BLOCK_M):
        offs_m = off + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        grad = tl.load(
            grad_ptr + offs_m[:, None] * N + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(DTYPE)
        a = tl.load(a_ptr + offs_m, mask=mask_m, other=0.0).to(DTYPE)
        acc += tl.sum(grad * a[:, None], axis=0)
    tl.store(out_ptr + offs_n, acc, mask=mask_n)


class Outer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight):
        assert inp.ndim == 1 and weight.ndim == 1, "Invalid input"
        dtype = torch.result_type(inp, weight)
        a = inp.to(dtype).contiguous()
        b = weight.to(dtype).contiguous()
        M = a.shape[0]
        N = b.shape[0]
        out = torch.empty((M, N), dtype=dtype, device=a.device)
        if M > 0 and N > 0:
            grid = (triton.cdiv(M, _BLOCK_M), triton.cdiv(N, _BLOCK_N))
            _outer_kernel[grid](
                a,
                b,
                out,
                M,
                N,
                a.stride(0),
                b.stride(0),
                out.stride(0),
                out.stride(1),
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                DTYPE=_compute_dtype(dtype),
            )
        ctx.save_for_backward(a, b)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        assert out_grad.ndim == 2, "invalid out_grad shape"
        a, b = ctx.saved_tensors
        grad = out_grad.contiguous()
        M = a.shape[0]
        N = b.shape[0]
        grad_a = torch.empty((M,), dtype=a.dtype, device=a.device)
        grad_b = torch.empty((N,), dtype=b.dtype, device=b.device)
        if M > 0 and N > 0:
            compute = _compute_dtype(a.dtype)
            _outer_grad_inp_kernel[(triton.cdiv(M, _BLOCK_M),)](
                grad,
                b,
                grad_a,
                M,
                N,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                DTYPE=compute,
            )
            _outer_grad_weight_kernel[(triton.cdiv(N, _BLOCK_N),)](
                grad,
                a,
                grad_b,
                M,
                N,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                DTYPE=compute,
            )
        return grad_a, grad_b


def outer(inp, weight):
    return Outer.apply(inp, weight)
