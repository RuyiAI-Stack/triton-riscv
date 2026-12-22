import os

import torch
import triton
import triton.language as tl


@triton.jit
def bmm_kernel(
    A,
    B,
    Out,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
    IS_CPU_FP16: tl.constexpr = False,
):
    pid_b = tl.program_id(2)
    A += pid_b * stride_ab
    B += pid_b * stride_bb
    Out += pid_b * stride_ob

    pidx = tl.program_id(0)
    pidy = tl.program_id(1)

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        gridx = tl.num_programs(0)
        gridy = tl.num_programs(1)
        pid = pidx + pidy * gridx
        num_CTA_per_group = gridy * GROUP_M
        group_id = pid // num_CTA_per_group
        inner_group_id = pid % num_CTA_per_group
        GROUP_SIZE = tl.where(
            (group_id * GROUP_M + GROUP_M) > gridx, gridx % GROUP_M, GROUP_M
        )
        pid_m = group_id * GROUP_M + inner_group_id % GROUP_SIZE
        pid_n = inner_group_id // GROUP_SIZE

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    o_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

    num_iters = tl.cdiv(K, TILE_K)
    if IS_FP64:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        o = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for _ in range(num_iters):
        if DIVISIBLE_K:
            if DIVISIBLE_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            if DIVISIBLE_N:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            mask_k = offs_k < K
            if DIVISIBLE_M:
                a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
            else:
                a = tl.load(
                    a_ptrs,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
            if DIVISIBLE_N:
                b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
            else:
                b = tl.load(
                    b_ptrs,
                    mask=mask_k[:, None] & mask_n[None, :],
                    other=0.0,
                )

        offs_k += TILE_K
        a_ptrs += TILE_K * stride_ak
        b_ptrs += TILE_K * stride_bk

        if IS_CPU_FP16:
            o = tl.dot(a, b, o, allow_tf32=False)
        else:
            o += tl.dot(a, b, allow_tf32=False)

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = None
    elif DIVISIBLE_M and not DIVISIBLE_N:
        mask_c = mask_n[None, :]
    elif not DIVISIBLE_M and DIVISIBLE_N:
        mask_c = mask_m[:, None]
    else:
        mask_c = mask_m[:, None] & mask_n[None, :]
    tl.store(o_ptrs, o, mask_c)


def _launch_bmm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor:
    batch, M, K = a.shape
    _, _, N = b.shape
    supplied_out = out is not None
    if out is None:
        out = torch.empty((batch, M, N), dtype=a.dtype, device=a.device)
    elif out.shape != (batch, M, N):
        raise ValueError("Output shape mismatch")

    result = out
    if os.getenv("TRITON_RISCV_K3_BMM") == "1":
        from ._k3_bmm import overlaps, try_k3_bmm

        if supplied_out and (out.is_neg() or overlaps(out, a) or overlaps(out, b)):
            out = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        elif try_k3_bmm(a, b, out):
            return out

        a = a.resolve_neg()
        b = b.resolve_neg()

    is_cpu_fp16 = (
        a.device.type == "cpu" and a.dtype == b.dtype == out.dtype == torch.float16
    )

    if is_cpu_fp16:
        group_m = 1
        # Use the wider K tile only when it is unmasked and leaves enough work for eight threads.
        if (
            K >= 256
            and M % 64 == N % 64 == K % 256 == 0
            and batch * (M // 64) * (N // 64) >= 8
        ):
            tile_m, tile_n, tile_k = 64, 64, 256
        else:
            tile_m = 32
            tile_n = 16 if N <= 16 else 32
            tile_k = 64 if K >= 64 and K % 64 == 0 else 32
    else:
        tile_m, tile_n, tile_k = 128, 128, 32
        group_m = 8
    grid = (
        triton.cdiv(M, tile_m),
        triton.cdiv(N, tile_n),
        batch,
    )
    bmm_kernel[grid](
        a,
        b,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=tile_k,
        GROUP_M=group_m,
        DIVISIBLE_M=(M % tile_m == 0),
        DIVISIBLE_N=(N % tile_n == 0),
        DIVISIBLE_K=(K % tile_k == 0),
        IS_FP64=(a.dtype == torch.float64),
        IS_CPU_FP16=is_cpu_fp16,
    )
    if result is not out:
        result.copy_(out)
    return result


def bmm(A, B):
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    return _launch_bmm(A, B, None)


def bmm_out(A, B, out):
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    return _launch_bmm(A, B, out)
