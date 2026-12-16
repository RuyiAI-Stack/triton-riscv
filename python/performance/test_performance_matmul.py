import os

import torch

import triton
import triton.language as tl
import benchmark
from triton.backends.triton_shared.driver import CPUDriver

triton.runtime.driver.set_active(CPUDriver())
_WARNED_FALLBACK = False


def _warn_fallback_once(message: str):
    global _WARNED_FALLBACK
    if not _WARNED_FALLBACK:
        print(message)
        _WARNED_FALLBACK = True


@triton.jit
def _pack_b32_kernel(
    b_ptr, packed_ptr, K: tl.constexpr, N: tl.constexpr, BLOCK_K: tl.constexpr
):
    panel = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    cols = tl.arange(0, 32)
    src = b_ptr + (rows[:, None] * N + panel * 32 + cols[None, :])
    dst = packed_ptr + ((panel * K + rows[:, None]) * 32 + cols[None, :])
    if K % BLOCK_K == 0:
        tl.store(dst, tl.load(src))
    else:
        valid = rows[:, None] < K
        tl.store(dst, tl.load(src, mask=valid, other=0), mask=valid)


def _pack_b32(b: torch.Tensor) -> torch.Tensor:
    """Pack B[k, p*32+j] into contiguous panels P[p, k, j]."""
    k, n = b.shape
    packed = b.new_empty((n // 32, k, 32))
    block_k = 64
    _pack_b32_kernel[(n // 32, triton.cdiv(k, block_k))](
        b, packed, k, n, BLOCK_K=block_k
    )
    return packed


@triton.jit
def matmul_kernel_aligned(
    a_ptr,
    b_ptr,
    c_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    ACTIVATION: tl.constexpr,
    PACKED_B: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    COLS: tl.constexpr = 32 if PACKED_B else BLOCK_SIZE_N
    offs_m = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    cols = tl.arange(0, COLS)
    a_tile = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    for panel in range(BLOCK_SIZE_N // COLS):
        first_col = pid_n.to(tl.int64) * BLOCK_SIZE_N + panel * COLS
        offs_n = first_col + cols
        if PACKED_B:
            # P[p, k, j] starts at p*K*32, where first_col is p*32.
            b_ptrs = b_ptr + first_col * K + (offs_k[:, None] * 32 + cols[None, :])
            b_step = BLOCK_SIZE_K * 32
        else:
            b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
            b_step = BLOCK_SIZE_K * tl.cast(stride_bk, tl.int64)

        a_ptrs = a_tile
        accumulator = tl.zeros((BLOCK_SIZE_M, COLS), dtype=tl.float32)
        for _ in range(0, K, BLOCK_SIZE_K):
            accumulator = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), accumulator)
            a_ptrs += BLOCK_SIZE_K * tl.cast(stride_ak, tl.int64)
            b_ptrs += b_step

        if ACTIVATION == "leaky_relu":
            accumulator = leaky_relu(accumulator)
        c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
        tl.store(c_ptrs, accumulator.to(tl.float32))


@triton.jit
def leaky_relu(x):
    x = x + 1
    return tl.where(x >= 0, x, 0.01 * x)


def matmul(a, b, activation=""):
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    assert b.is_contiguous(), "Matrix B must be contiguous"
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    # CPU lowering materializes each Triton program's tiles in temporary
    # buffers.  Prefer the largest aligned tile so those buffers and the
    # launcher are reused for more arithmetic, while retaining the original
    # 32x64 minimum tile for smaller shapes.
    openmp_threads = max(1, int(os.getenv("TRITON_RISCV_OPENMP_THREADS", "1")))
    block_m_cap = max(32, 512 // openmp_threads)
    block_size_m = next(
        (
            block
            for block in (256, 128, 64, 32)
            if block <= block_m_cap and M % block == 0
        ),
        32,
    )
    m_programs = triton.cdiv(M, block_size_m)
    n_programs_needed = max(1, triton.cdiv(openmp_threads, m_programs))
    block_n_cap = max(64, N // n_programs_needed)
    block_size_n = next(
        (
            block
            for block in (512, 256, 128, 64)
            if block <= block_n_cap and N % block == 0
        ),
        64,
    )
    block_size_k = next(
        (block for block in (512, 256, 128, 64, 32, 16) if K % block == 0),
        16,
    )
    if openmp_threads == 1:
        # On the C920, a 32x32 output tile keeps the fixed-width RVV
        # accumulator working set cache-resident. A 64-wide K chunk amortizes
        # loop overhead without recreating the large temporary tiles used by
        # the throughput-oriented multi-thread configuration.
        block_size_m = next((block for block in (32, 16, 8) if M % block == 0), 8)
        block_size_n = next((block for block in (32, 16, 8) if N % block == 0), 8)
        block_size_k = next((block for block in (64, 32, 16, 8) if K % block == 0), 8)
    block_size_m = int(os.getenv("TRITON_RISCV_MATMUL_BLOCK_M", block_size_m))
    block_size_n = int(os.getenv("TRITON_RISCV_MATMUL_BLOCK_N", block_size_n))
    block_size_k = int(os.getenv("TRITON_RISCV_MATMUL_BLOCK_K", block_size_k))
    aligned = M % block_size_m == 0 and N % block_size_n == 0 and K % block_size_k == 0
    if not aligned:
        _warn_fallback_once(
            "[matmul] Falling back to torch.matmul for non-aligned shapes to avoid masked staging."
        )
        result = torch.matmul(a, b)
        if activation == "leaky_relu":
            result = torch.where(result + 1 >= 0, result + 1, 0.01 * (result + 1))
        return result

    packed_b = (
        a.dtype == b.dtype == torch.float32
        and min(M, N, K) > 0
        and block_size_n % 32 == 0
    )
    rhs = _pack_b32(b) if packed_b else b
    matmul_kernel_aligned[grid](
        a,
        rhs,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        rhs.stride(-2),
        rhs.stride(-1),
        c.stride(0),
        c.stride(1),
        ACTIVATION=activation,
        BLOCK_SIZE_M=block_size_m,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_M=8,
        PACKED_B=packed_b,
        allow_fp_reassoc=True,
    )
    return c


def bench_matmul(M, N, K):
    a = torch.randn((M, K), device="cpu", dtype=torch.float32)
    b = torch.randn((K, N), device="cpu", dtype=torch.float32)
    benchmark.compare_providers(
        f"bench_matmul(M={M}, N={N}, K={K})",
        {
            "torch": lambda: torch.matmul(a, b),
            "triton-riscv": lambda: matmul(a, b),
        },
        rtol=1e-3,
        atol=1e-2,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for M, N, K in [(512, 512, 1024), (1024, 1024, 1536), (1536, 1536, 2048)]:
        bench_matmul(M, N, K)
