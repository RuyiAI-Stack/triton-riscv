import os

import torch
import triton
import triton.language as tl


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
    IS_FP64: tl.constexpr,
    IS_CPU_FP16: tl.constexpr,
    FULL_TILES: tl.constexpr,
    SKIP_BIAS: tl.constexpr,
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
        if FULL_TILES:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            mask_k = offs_k < K - k * BLOCK_SIZE_K
            a = tl.load(
                a_ptrs, mask=(offs_am[:, None] < M) & mask_k[None, :], other=0.0
            )
            b = tl.load(
                b_ptrs, mask=mask_k[:, None] & (offs_bn[None, :] < N), other=0.0
            )
        if IS_FP64:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        if IS_CPU_FP16:
            accumulator = tl.dot(a, b, accumulator, allow_tf32=False)
        else:
            accumulator += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
    if FULL_TILES:
        c_mask = None
    else:
        c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)

    if SKIP_BIAS:
        accumulator = accumulator * alpha
    else:
        i_ptrs = i_ptr + stride_im * offs_am[:, None] + stride_in * offs_bn[None, :]
        if FULL_TILES:
            bias = tl.load(i_ptrs)
        else:
            bias = tl.load(i_ptrs, mask=c_mask, other=0.0)
        if bias.dtype == tl.float16 or bias.dtype == tl.bfloat16:
            bias = bias.to(tl.float32)
        accumulator = accumulator * alpha + bias * beta
    tl.store(c_ptrs, accumulator, mask=c_mask)


def addmm(bias, mat1, mat2, *, beta: int | float = 1, alpha: int | float = 1):
    return _launch_addmm(bias, mat1, mat2, beta=beta, alpha=alpha, out=None)


def addmm_out(
    bias, mat1, mat2, *, beta: int | float = 1, alpha: int | float = 1, out=None
):
    return _launch_addmm(bias, mat1, mat2, beta=beta, alpha=alpha, out=out)


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Check byte spans, conservatively including holes in strided views."""
    if a.device != b.device or any(
        t.layout != torch.strided or t.numel() == 0 for t in (a, b)
    ):
        return False
    a_start, b_start = a.data_ptr(), b.data_ptr()
    a_end = a_start + a.element_size() * (
        1 + sum((size - 1) * stride for size, stride in zip(a.shape, a.stride()))
    )
    b_end = b_start + b.element_size() * (
        1 + sum((size - 1) * stride for size, stride in zip(b.shape, b.stride()))
    )
    return a_start < b_end and b_start < a_end


def _launch_addmm(
    bias: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: int | float,
    alpha: int | float,
    out: torch.Tensor | None,
    cast_bias: bool = False,
) -> torch.Tensor:
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    M, K = mat1.shape
    _, N = mat2.shape

    if out is None:
        result = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    else:
        assert out.shape == (M, N), "Incompatible output shape"
        result = out

    target = result
    if out is not None and (
        out.is_neg() or any(_overlaps(out, t) for t in (mat1, mat2, bias))
    ):
        target = torch.empty(out.shape, device=out.device, dtype=out.dtype)
    elif alpha == beta == 1 and os.getenv("TRITON_RISCV_K3_ADDMM") == "1":
        from ._k3_addmm import try_k3_addmm

        if try_k3_addmm(bias, mat1, mat2, result):
            return result

    mat1 = mat1.resolve_neg().contiguous()
    mat2 = mat2.resolve_neg()
    bias = bias.resolve_neg()
    if cast_bias:
        bias = bias.to(target.dtype)
    bias = bias.broadcast_to(target.shape)

    is_cpu_fp16 = (
        mat1.device.type == "cpu"
        and mat1.dtype == mat2.dtype == bias.dtype == target.dtype == torch.float16
    )
    # Keep at least one full output tile per A100 core with the wider K tile.
    if (
        is_cpu_fp16
        and K >= 256
        and M % 32 == N % 64 == K % 256 == 0
        and (M // 32) * (N // 64) >= 8
    ):
        block_m, block_n, block_k = 32, 64, 256
    else:
        block_m, block_n, block_k = 32, 32, 32
    full_tiles = is_cpu_fp16 and M % block_m == N % block_n == K % block_k == 0

    grid = (
        triton.cdiv(M, block_m),
        triton.cdiv(N, block_n),
    )

    addmm_kernel[grid](
        mat1,
        mat2,
        bias,
        target,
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
        target.stride(0),
        target.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        IS_FP64=mat1.dtype == torch.float64,
        IS_CPU_FP16=is_cpu_fp16,
        FULL_TILES=full_tiles,
        SKIP_BIAS=beta == 0,
    )
    if target is not result:
        with torch.no_grad():
            result.copy_(target)
    return result


def addmm_dtype(
    bias, mat1, mat2, out_dtype, *, beta: int | float = 1, alpha: int | float = 1
):
    out = torch.empty(
        (mat1.shape[0], mat2.shape[1]),
        device=mat1.device,
        dtype=out_dtype,
    )
    return addmm_dtype_out(bias, mat1, mat2, out_dtype, beta=beta, alpha=alpha, out=out)


def addmm_dtype_out(
    bias, mat1, mat2, out_dtype, *, beta: int | float = 1, alpha: int | float = 1, out
):
    if mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got {mat1.dtype} and {mat2.dtype}"
        )
    if out.dtype != out_dtype:
        raise RuntimeError(
            "out_dtype must be the same as the dtype of the provided out tensor"
        )
    if not (
        out_dtype == mat1.dtype
        or (
            out_dtype == torch.float32 and mat1.dtype in (torch.float16, torch.bfloat16)
        )
    ):
        raise RuntimeError(
            "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs"
        )
    if bias.dtype != out_dtype and bias.dtype != mat1.dtype:
        raise RuntimeError("self dtype must match either out_dtype or mat1 dtype")

    return _launch_addmm(
        bias, mat1, mat2, beta=beta, alpha=alpha, out=out, cast_bias=True
    )
