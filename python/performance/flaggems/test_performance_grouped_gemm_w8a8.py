"""FlagGems CPU benchmark for grouped_gemm_w8a8; extracted from grouped_gemm_w8a8."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _expert_tile_plan(m_rows, block_m):
    # (row_start, row_end, expert) per M-tile, contiguous per expert.
    lengths = m_rows.to(torch.int64)
    ends = torch.cumsum(lengths, 0)
    starts = ends - lengths
    tiles = (lengths + block_m - 1) // block_m
    total_tiles = int(tiles.sum())
    tile_starts = torch.cumsum(tiles, 0) - tiles
    tile_ids = torch.arange(total_tiles, dtype=torch.int64)
    expert = torch.repeat_interleave(torch.arange(lengths.numel()), tiles)
    within = tile_ids - tile_starts[expert]
    plan = torch.empty((total_tiles, 3), dtype=torch.int32)
    plan[:, 0] = starts[expert] + within * block_m
    plan[:, 1] = ends[expert]
    plan[:, 2] = expert
    return plan


_BLOCK_M = 64


_BLOCK_N = 128


@triton.jit(do_not_specialize=["N", "K"])
def grouped_gemm_int8_kernel(
    A,
    As,
    B,
    Bs,
    C,
    Plan,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Plan rows: (row_start of this tile, row_end of its expert, expert)
    entry = Plan + tile * 3
    row_start = tl.load(entry)
    row_end = tl.load(entry + 1)
    expert = tl.load(entry + 2)

    rows = (row_start + tl.arange(0, BLOCK_M)).to(tl.int64)
    columns = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    reduction = tl.arange(0, BLOCK_K)
    weight_base = expert.to(tl.int64) * N * K

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    for chunk in range(tl.cdiv(K, BLOCK_K)):
        offsets_k = chunk * BLOCK_K + reduction
        # int8 dot inputs: masked (other=0) tiles on every boundary —
        # rows past row_end, columns past N, and the K tail (K=129).
        activation = tl.load(
            A + rows[:, None] * K + offsets_k[None, :],
            (rows[:, None] < row_end) & (offsets_k[None, :] < K),
            0,
        )
        weight = tl.load(
            B + weight_base + columns[None, :] * K + offsets_k[:, None],
            (columns[None, :] < N) & (offsets_k[:, None] < K),
            0,
        )
        accumulator = tl.dot(activation, weight, accumulator, out_dtype=tl.int32)

    # per-row / per-channel scales, fp32; padding lanes read as 0 and are
    # killed by the store mask anyway
    row_scale = tl.load(As + rows, rows < row_end, 0)
    channel_scale = tl.load(Bs + expert.to(tl.int64) * N + columns, columns < N, 0)
    scaled = accumulator.to(tl.float32) * row_scale[:, None]
    scaled = scaled * channel_scale[None, :]
    tl.store(
        C + rows[:, None] * N + columns[None, :],
        scaled.to(tl.bfloat16),
        (rows[:, None] < row_end) & (columns[None, :] < N),
    )


_BLOCK_K = 64


def grouped_gemm_w8a8(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
    m_indices: torch.Tensor,
    m_rows: torch.Tensor,
) -> None:
    """Write grouped INT8 NT GEMM with FP32 row/channel scales into BF16 C."""
    if A.ndim != 2 or B.ndim != 3:
        raise ValueError("A must be [M,K] and B must be [E,N,K]")
    M, K = A.shape
    E, N, weight_k = B.shape
    tensors = (A, As, B, Bs, C, m_indices, m_rows)
    dtypes = (
        torch.int8,
        torch.float32,
        torch.int8,
        torch.float32,
        torch.bfloat16,
        torch.int32,
        torch.int32,
    )
    if any(t.dtype != dtype for t, dtype in zip(tensors, dtypes)):
        raise NotImplementedError(
            "requires INT8 A/B, FP32 scales, BF16 C, INT32 metadata"
        )
    if any(t.device != A.device for t in tensors):
        raise ValueError("all tensors must be on the same device")
    if not all(t.is_contiguous() for t in tensors):
        raise NotImplementedError("only contiguous tensors are supported")
    shapes = ((M, 1), (E, N, 1), (M, N), (M,), (E,))
    if weight_k != K or any(
        tuple(t.shape) != shape
        for t, shape in zip((As, Bs, C, m_indices, m_rows), shapes)
    ):
        raise ValueError("incompatible scales, output or expert metadata shapes")
    if K > 131071 or (M > 0 and E == 0):
        raise ValueError("requires K <= 131071 and experts for nonempty input")
    output_start = C.data_ptr()
    output_end = output_start + C.numel() * C.element_size()
    for tensor in (A, As, B, Bs, m_indices, m_rows):
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        if output_start < end and start < output_end:
            raise ValueError("C must not overlap an input")
    if M == 0 or N == 0:
        return

    plan = _expert_tile_plan(m_rows, _BLOCK_M)
    grid = (plan.shape[0], triton.cdiv(N, _BLOCK_N))
    grouped_gemm_int8_kernel[grid](
        A,
        As,
        B,
        Bs,
        C,
        plan,
        N,
        K,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
    )


def _make_case(lengths, n, k, seed=20261019):
    torch.manual_seed(seed)
    m, e = sum(lengths), len(lengths)
    A = torch.randint(-128, 128, (m, k), dtype=torch.int8)
    B = torch.randint(-128, 128, (e, n, k), dtype=torch.int8)
    As = 0.005 + 0.01 * torch.rand((m, 1))
    Bs = 0.005 + 0.01 * torch.rand((e, n, 1))
    C = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
    rows = torch.tensor(lengths, dtype=torch.int32)
    indices = torch.repeat_interleave(
        torch.arange(e, dtype=torch.int32), rows, output_size=m
    )
    return A, As, B, Bs, C, indices, rows


def _torch_grouped_gemm(a, sa, b, sb, lengths, output):
    start = 0
    for expert, rows in enumerate(lengths):
        stop = start + rows
        dot = torch._int_mm(a[start:stop], b[expert].T)
        scaled = dot * sa[start:stop]
        scaled.mul_(sb[expert, :, 0])
        output[start:stop].copy_(scaled)
        start = stop
    return output


def bench_grouped_gemm_w8a8(lengths, n, k):
    a, sa, b, sb, out, indices, counts = _make_case(lengths, n, k)

    reference_out = torch.empty_like(out)

    def triton_forward():
        grouped_gemm_w8a8(a, sa, b, sb, out, indices, counts)
        return out

    benchmark.compare_providers(
        f"grouped_gemm_w8a8(lengths={lengths}, n={n}, k={k})",
        {
            "torch": lambda: _torch_grouped_gemm(a, sa, b, sb, lengths, reference_out),
            "triton-riscv": lambda: triton_forward(),
        },
        rtol=1.6e-2,
        atol=1e-3,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        ((16384, 8192, 24576, 16384), 2048, 256),
        ((12288, 8192, 20480), 4096, 128),
        ((24576, 16384), 4096, 512),
    ]:
        bench_grouped_gemm_w8a8(*shape)
