"""FlagGems CPU benchmark for matmuladd; extracted from matmuladd."""

import sys
from pathlib import Path
import triton
import triton.language as tl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _broadcastable_to(s1, s2):
    r1 = len(s1)
    if r1 == 0:
        return True
    r2 = len(s2)
    if r2 == 0:  # r1 > 0
        return False

    if r1 > r2:
        return False

    d = r2 - r1
    for i in range(r1):
        if s1[i] == 1 or s1[i] == s2[d + i]:
            continue
        return False
    return True


BLOCK_SIZE_M = 128


BLOCK_SIZE_N = 128


BLOCK_SIZE_K = 32


@triton.jit
def matmuladd_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias_m,
    stride_bias_n,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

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
        accumulator += tl.dot(a, b, allow_tf32=False)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    bias_ptrs = (
        bias_ptr + stride_bias_m * offs_cm[:, None] + stride_bias_n * offs_cn[None, :]
    )
    bias_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)

    accumulator = accumulator + bias
    c = accumulator.to(bias.dtype)

    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, c, mask=bias_mask)


def _matmuladd(input, other, bias, out=None):
    assert input.shape[1] == other.shape[0], "Incompatible dimensions"
    assert _broadcastable_to(bias.shape, (input.shape[0], other.shape[1])), (
        "Incompatible input shape"
    )
    M, K = input.shape
    _, N = other.shape
    if out is None:
        out = torch.empty((M, N), device=input.device, dtype=input.dtype)
    else:
        assert out.shape == (M, N), "Incompatible output shape"
    input = input.contiguous()
    bias = bias.broadcast_to(out.shape)

    grid = (
        triton.cdiv(M, BLOCK_SIZE_M),
        triton.cdiv(N, BLOCK_SIZE_N),
    )
    matmuladd_kernel[grid](
        input,
        other,
        out,
        bias,
        M,
        N,
        K,
        input.stride(0),
        input.stride(1),
        other.stride(0),
        other.stride(1),
        out.stride(0),
        out.stride(1),
        bias.stride(0),
        bias.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
    )
    return out


def matmuladd(input, other, bias):
    """Matrix multiplication with addition: output = matmul(input, other) + bias"""
    return _matmuladd(input, other, bias)


def bench_matmuladd(m, k, n):
    a = torch.randn(m, k, dtype=torch.float32)
    b = torch.randn(k, n, dtype=torch.float32)
    bias = torch.randn(n, dtype=torch.float32)

    def check_outputs(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        # The source test uses a double-precision oracle only for validation.
        precise = a.double() @ b.double() + bias.double()
        torch.testing.assert_close(actual, precise.float(), rtol=1e-3, atol=1e-3)

    benchmark.compare_providers(
        f"matmuladd(m={m}, k={k}, n={n})",
        {
            "torch": lambda: torch.addmm(bias, a, b),
            "triton-riscv": lambda: matmuladd(a, b, bias),
        },
        check=check_outputs,
        rtol=1e-3,
        atol=1e-3,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (4096, 5120, 4096),
        (6144, 3584, 4096),
        (3328, 5632, 5120),
    ]:
        bench_matmuladd(*shape)
