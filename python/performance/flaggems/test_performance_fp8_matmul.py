"""FP8 Matrix Multiplication — Triton Kernel (Block-wise Scaling).

Fixed config version for H20 deployment (no autotune warmup).

API:
    fp8_matmul(a, a_s, b, b_s) -> Tensor

    a:   (..., K)                    float8_e4m3fn, contiguous
    a_s: (..., K // group_size)      float32, per-token-group scale
    b:   (N, K)                      float8_e4m3fn, contiguous
    b_s: (ceil(N / group_size), ceil(K / group_size))  float32, per-block scale
    group_size = 128

    Returns: (..., N) bfloat16

Based on v45. Fixed config: BLOCK_M=64, BLOCK_N=64, BLOCK_K=128,
GROUP_SIZE_M=4, num_stages=3, num_warps=4 (best for M>=128 on H20).
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


import torch
import triton
import triton.language as tl


GROUP_SIZE = 128

# Fixed config — best for M>=128 on H20 (covers majority of production shapes)
BLOCK_M = 64
BLOCK_N = 64
BLOCK_K = 128
GROUP_SIZE_M = 4
# CPU backend ignores GPU pipeline/warp knobs; num_stages>1 can drop the K loop.
NUM_STAGES = 1
NUM_WARPS = 1

# Debug print helper (flush immediately for real-time visibility)
# def _p(msg):
#     rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
#     print(f"[fp8_matmul][rank{rank}] {msg}", flush=True)


@triton.jit
def fp8_matmul_kernel(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_as_m,
    stride_as_k,
    stride_bs_n,
    stride_bs_k,
    GROUP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m_raw = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_raw = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = offs_m_raw % M
    offs_n = offs_n_raw % N
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk

    as_ptrs = As + offs_m * stride_as_m
    offs_bs_n = offs_n // GROUP_K
    bs_scalar_n_idx = pid_n * BLOCK_N // GROUP_K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_iters = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k_iters):
        k_idx = k * BLOCK_K // GROUP_K
        a_s = tl.load(as_ptrs + k_idx * stride_as_k)

        if BLOCK_N <= GROUP_K:
            b_s_val = tl.load(Bs + bs_scalar_n_idx * stride_bs_n + k_idx * stride_bs_k)
        else:
            b_s = tl.load(Bs + offs_bs_n * stride_bs_n + k_idx * stride_bs_k)

        mask_k = offs_k < K - k * BLOCK_K
        # CPU has no fp8 tensor-core dots; compute in f32.
        a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=mask_k[None, :], other=0.0).to(tl.float32)

        dot = tl.dot(a, tl.trans(b))

        if BLOCK_N <= GROUP_K:
            acc += dot * (a_s[:, None] * b_s_val)
        else:
            acc += dot * (a_s[:, None] * b_s[None, :])

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Store f32 on CPU. f32->bf16 in-kernel uses __truncsfbf2 with an ABI
    # that zeros the tile on RISC-V (g++ vs llc). Convert on the host instead.
    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    store_mask = (offs_m_raw[:, None] < M) & (offs_n_raw[None, :] < N)
    tl.store(c_ptrs, acc, mask=store_mask)


def fp8_matmul(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Block-wise scaled FP8 matrix multiplication.

    Args:
        a:   (..., K)                        float8_e4m3fn, contiguous
        a_s: (..., K // 128)                 float32, per-token-group scale
        b:   (N, K)                          float8_e4m3fn, contiguous
        b_s: (ceil(N / 128), ceil(K / 128))  float32, per-block scale
        scale_dtype: Scale storage dtype. float8_e8m0fnu scales are converted
            to float32 before launch.

    Returns:
        (..., N) bfloat16
    """
    assert b.ndim == 2
    assert a.is_contiguous() and b.is_contiguous()
    assert a_s.is_contiguous() and b_s.is_contiguous()

    K = a.size(-1)
    M = a.numel() // K
    N, K2 = b.shape
    assert K == K2
    k_groups = triton.cdiv(K, GROUP_SIZE)
    n_groups = triton.cdiv(N, GROUP_SIZE)
    assert a_s.size(-1) >= k_groups
    assert b_s.ndim == 2 and b_s.size(0) >= n_groups and b_s.size(1) >= k_groups

    if scale_dtype == torch.float8_e8m0fnu:
        a_s = a_s.to(torch.float32)
        b_s = b_s.to(torch.float32)

    out_shape = (*a.size()[:-1], N)
    a_2d = a.view(M, K)
    a_s_2d = a_s.view(M, -1)

    C = torch.empty((M, N), device=a.device, dtype=torch.float32)

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

    fp8_matmul_kernel[grid](
        a_2d,
        b,
        C,
        a_s_2d,
        b_s,
        M,
        N,
        K,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        C.stride(0),
        C.stride(1),
        a_s_2d.stride(0),
        a_s_2d.stride(1),
        b_s.stride(0),
        b_s.stride(1),
        GROUP_K=GROUP_SIZE,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        num_stages=NUM_STAGES,
        num_warps=NUM_WARPS,
    )

    return C.view(out_shape).to(torch.bfloat16)


def torch_fp8_matmul(a, a_scales, b, b_scales):
    m, k = a.shape
    n = b.shape[0]
    k_groups = k // GROUP_SIZE
    a_f32 = a.float().view(m, k_groups, GROUP_SIZE)
    a_f32.mul_(a_scales.unsqueeze(-1))
    b_f32 = b.float().view(n, k_groups, GROUP_SIZE)
    row_scales = b_scales.repeat_interleave(GROUP_SIZE, dim=0)[:n]
    b_f32.mul_(row_scales.unsqueeze(-1))
    return torch.mm(a_f32.view(m, k), b_f32.view(n, k).T).to(torch.bfloat16)


def bench_fp8_matmul(m, n, k):
    a = torch.randn(m, k, dtype=torch.float32).to(torch.float8_e4m3fn)
    b = torch.randn(n, k, dtype=torch.float32).to(torch.float8_e4m3fn)
    a_scales = torch.empty(m, k // GROUP_SIZE).uniform_(0.5, 1.5)
    b_scales = torch.empty(triton.cdiv(n, GROUP_SIZE), k // GROUP_SIZE).uniform_(
        0.5, 1.5
    )
    return benchmark.compare_providers(
        f"fp8_matmul(m={m}, n={n}, k={k})",
        {
            "torch": lambda: torch_fp8_matmul(a, a_scales, b, b_scales),
            "triton-riscv": lambda: fp8_matmul(a, a_scales, b, b_scales),
        },
        rtol=0.1,
        atol=0.1,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for m, n, k in [
        (768, 12288, 4096),
        (1536, 8192, 4096),
        (2048, 12288, 3072),
    ]:
        bench_fp8_matmul(m, n, k)
