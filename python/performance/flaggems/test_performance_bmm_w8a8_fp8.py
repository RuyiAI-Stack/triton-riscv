"""FlagGems CPU benchmark for bmm_w8a8_fp8; extracted from bmm_w8a8_fp8."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _get_bmm_w8a8_fp8_config(M, N, K, block_k):
    if K <= 64:
        if M <= 64:
            return 64, 32, 64, 1, 8, 3
        return 64, 16, 64, 2, 4, 2
    if M <= 64 and N <= 64:
        return 32, 32, 64, 4, 8, 3
    if M <= 128 and N <= 128:
        return 32, 16, 128, 2, 4, 2
    if M <= 256 and N <= 256:
        return 128, 16, 128, 1, 4, 2
    if M >= 2048 and N >= 2048:
        return 256, 32, 128, 2, 4, 2
    if M >= 1024 and N >= 1024:
        return 256, 32, 128, 1, 4, 2
    if M >= 512 and N >= 512:
        return 128, 32, 128, 8, 4, 3
    return 64, 16, 128, 2, 4, 2


@triton.jit
def bmm_w8a8_fp8_kernel(
    A,
    B,
    A_SCALE,
    B_SCALE,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_asb: tl.constexpr,
    stride_asm: tl.constexpr,
    stride_ask: tl.constexpr,
    stride_bsb: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid_b = tl.program_id(2)
    A += pid_b * stride_ab
    B += pid_b * stride_bb
    A_SCALE += pid_b * stride_asb
    B_SCALE += pid_b * stride_bsb
    OUT += pid_b * stride_ob

    pidx = tl.program_id(0)
    pidy = tl.program_id(1)

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        gridx = tl.num_programs(0)
        gridy = tl.num_programs(1)
        pid = pidx + pidy * gridx
        num_cta_per_group = gridy * GROUP_M
        group_id = pid // num_cta_per_group
        inner_group_id = pid % num_cta_per_group
        group_size = tl.where(
            (group_id * GROUP_M + GROUP_M) > gridx, gridx % GROUP_M, GROUP_M
        )
        pid_m = group_id * GROUP_M + inner_group_id % group_size
        pid_n = inner_group_id // group_size

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    if TILE_M > BLOCK_M:
        m_block_idx = offs_m // BLOCK_M
    else:
        m_block_idx = (pid_m * TILE_M) // BLOCK_M
    n_block_idx = (pid_n * TILE_N) // BLOCK_N
    a_scale_ptr = A_SCALE + m_block_idx * stride_asm
    b_scale_ptr = B_SCALE + n_block_idx * stride_bsn
    o_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

    acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    if BLOCK_K == K:
        if TILE_M > BLOCK_M:
            a_scale = tl.load(a_scale_ptr, mask=offs_m < M, other=0).to(tl.float32)[
                :, None
            ]
        else:
            a_scale = tl.load(a_scale_ptr).to(tl.float32)
        b_scale = tl.load(b_scale_ptr).to(tl.float32)
        for k_tile in range(NUM_K_TILES):
            k_offsets = k_tile * TILE_K + offs_k
            a_mask = (offs_m[:, None] < M) & (k_offsets[None, :] < K)
            b_mask = (k_offsets[:, None] < K) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            acc += tl.dot(a, b, allow_tf32=False)
            a_ptrs += TILE_K * stride_ak
            b_ptrs += TILE_K * stride_bk
        acc = acc * a_scale * b_scale
    else:
        for k_tile in range(NUM_K_TILES):
            k_offsets = k_tile * TILE_K + offs_k
            k_block_idx = (k_tile * TILE_K) // BLOCK_K
            a_mask = (offs_m[:, None] < M) & (k_offsets[None, :] < K)
            b_mask = (k_offsets[:, None] < K) & (offs_n[None, :] < N)
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            partial = tl.dot(a, b, allow_tf32=False)
            if TILE_M > BLOCK_M:
                a_scale = tl.load(
                    a_scale_ptr + k_block_idx * stride_ask,
                    mask=offs_m < M,
                    other=0,
                ).to(tl.float32)[:, None]
            else:
                a_scale = tl.load(a_scale_ptr + k_block_idx * stride_ask).to(tl.float32)
            b_scale = tl.load(b_scale_ptr + k_block_idx * stride_bsk).to(tl.float32)
            acc += partial * a_scale * b_scale
            a_ptrs += TILE_K * stride_ak
            b_ptrs += TILE_K * stride_bk

    o_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(o_ptrs, acc, mask=o_mask)


def bmm_w8a8_fp8(
    A,
    B,
    A_scale,
    B_scale,
    block_size=(128, 128, 128),
    out_dtype=torch.bfloat16,
    out=None,
):
    assert A.ndim == 3 and B.ndim == 3 and A_scale.ndim == 3 and B_scale.ndim == 3
    assert A.shape[0] == B.shape[0] == A_scale.shape[0] == B_scale.shape[0]
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    assert A.dtype in (torch.float8_e4m3fn, torch.float8_e5m2), "A must be fp8"
    assert B.dtype in (torch.float8_e4m3fn, torch.float8_e5m2), "B must be fp8"

    block_m, block_n, block_k = block_size
    batch, M, K = A.shape
    _, _, N = B.shape
    num_m_blocks = triton.cdiv(M, block_m)
    num_k_blocks = triton.cdiv(K, block_k)
    num_n_blocks = triton.cdiv(N, block_n)
    launch_block_m = M if M < block_m else block_m
    launch_block_k = K if K < block_k else block_k
    launch_block_n = N if N < block_n else block_n
    assert A_scale.shape == (batch, num_m_blocks, num_k_blocks)
    assert B_scale.shape == (batch, num_k_blocks, num_n_blocks)

    if out is None:
        out = torch.empty((batch, M, N), dtype=out_dtype, device=A.device)
    else:
        assert out.shape == (batch, M, N)
        assert out.dtype == out_dtype and out.device == A.device

    # The CPU backend only accepts e4m3 (fp8e4nv) pointers; e5m2 operands are
    # dequantized to fp16 on the host first, which is value-exact (every
    # finite e5m2 encoding is representable in fp16) and feeds the same
    # fp16->fp32 dot the kernel performs for e4m3. tl.dot requires matching
    # operand dtypes, so when either operand is e5m2 both are staged (e4m3
    # is exact in fp16 too); strides are read after the conversion.
    if A.dtype == torch.float8_e5m2 or B.dtype == torch.float8_e5m2:
        A = A.to(torch.float16)
        B = B.to(torch.float16)

    def grid_fn(meta):
        return (
            triton.cdiv(M, meta["TILE_M"]),
            triton.cdiv(N, meta["TILE_N"]),
            batch,
        )

    (
        tile_m,
        tile_n,
        tile_k,
        group_m,
        num_warps,
        num_stages,
    ) = _get_bmm_w8a8_fp8_config(M, N, K, launch_block_k)
    assert launch_block_m % tile_m == 0 or tile_m % launch_block_m == 0
    assert launch_block_k % tile_k == 0, "block_k must be divisible by TILE_K"
    assert launch_block_n % tile_n == 0, "block_n must be divisible by TILE_N"

    bmm_w8a8_fp8_kernel[grid_fn](
        A,
        B,
        A_scale,
        B_scale,
        out,
        M,
        N,
        K,
        NUM_K_TILES=triton.cdiv(K, tile_k),
        BLOCK_M=launch_block_m,
        BLOCK_K=launch_block_k,
        BLOCK_N=launch_block_n,
        stride_ab=A.stride(0),
        stride_am=A.stride(1),
        stride_ak=A.stride(2),
        stride_bb=B.stride(0),
        stride_bk=B.stride(1),
        stride_bn=B.stride(2),
        stride_asb=A_scale.stride(0),
        stride_asm=A_scale.stride(1),
        stride_ask=A_scale.stride(2),
        stride_bsb=B_scale.stride(0),
        stride_bsk=B_scale.stride(1),
        stride_bsn=B_scale.stride(2),
        stride_ob=out.stride(0),
        stride_om=out.stride(1),
        stride_on=out.stride(2),
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=tile_k,
        GROUP_M=group_m,
    )
    return out


def _rowwise_fp8_mm(a, b, row_scale, col_scale, out_dtype):
    # ATen CPU supports row-wise FP32 scales for E4M3 operands.
    return torch.ops.aten._scaled_mm_v2(
        a,
        b,
        [row_scale],
        [1],
        [0],
        [col_scale],
        [1],
        [0],
        None,
        out_dtype,
        [],
        False,
    )


def _torch_block_scaled_bmm(a, b, sa, sb):
    batch, m, k = a.shape
    n = b.shape[-1]
    result = torch.zeros(batch, m, n, dtype=torch.float32)
    block = 128
    for i in range(batch):
        for tile in range(k // block):
            part = slice(tile * block, (tile + 1) * block)
            row_scale = sa[i, :, tile].repeat_interleave(block)[:, None]
            col_scale = sb[i, tile, :].repeat_interleave(block)[None, :]
            partial = _rowwise_fp8_mm(
                a[i, :, part].contiguous(),
                b[i, part, :].T.contiguous().T,
                row_scale,
                col_scale,
                torch.float32,
            )
            result[i].add_(partial)
    return result.to(torch.bfloat16)


def bench_bmm_w8a8_fp8(batch, m, k, n):
    a = (torch.randn(batch, m, k) * 0.25).to(torch.float8_e4m3fn)
    b = (torch.randn(batch, k, n) * 0.25).to(torch.float8_e4m3fn)
    sa = torch.rand(batch, m // 128, k // 128) + 0.5
    sb = torch.rand(batch, k // 128, n // 128) + 0.5
    benchmark.compare_providers(
        f"bmm_w8a8_fp8(batch={batch}, m={m}, k={k}, n={n})",
        {
            "torch": lambda: _torch_block_scaled_bmm(a, b, sa, sb),
            "triton-riscv": lambda: bmm_w8a8_fp8(a, b, sa, sb),
        },
        rtol=1e-2,
        atol=1e-2,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (24, 1024, 1024, 1024),
        (32, 768, 1024, 1024),
        (12, 2048, 1024, 1536),
    ]:
        bench_bmm_w8a8_fp8(*shape)
