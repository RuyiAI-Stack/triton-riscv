"""Triton implementation of the Ascend grouped INT8 W8A8 GEMM.

Ported from upstream FlagGems
runtime/backend/_ascend/ops/grouped_gemm_w8a8.py (the semantic authority
for the int8 non-block-scaled grouped GEMM).

Grouped NT GEMM with per-row and per-channel FP32 scales written into a
caller-provided BF16 buffer C; the entry returns None and every row of
every non-empty expert must be written:

    C[i, :] = (A[i, :] @ B[e, :, :].T) * As[i, 0] * Bs[e, :, 0]

where e is the expert of row i.  Expert rows are contiguous in ascending
expert order; ``m_rows`` (lengths per expert, prefix offsets are its
cumsum) must be nonnegative, sum to M, and agree with ``m_indices``.
These values are caller preconditions and are not re-derived from
``m_indices``.

INT8 operands accumulate in INT32 via tl.dot(out_dtype=tl.int32); the
exact dot is scaled in FP32 and rounded once to BF16, which matches the
per-expert float64 reference within 1 bf16 ulp.  K <= 131071 keeps the
worst-case |acc| = K * 127 * 127 inside INT32.  m_i = 0 experts produce
no tiles; M == 0 / N == 0 return without launching (numel-0 C is left
untouched); K == 0 skips the dot loop and writes zeroed rows.

Porting notes (repo conventions):
  - The Ascend plan kernel (grouped_gemm_plan) runs on-device to avoid an
    NPU sync; on this CPU backend the same (row_start, row_end, expert)
    triple per M-tile is built host-side with torch ops before launch.
  - The Ascend ROW_MODE (one tile per row, expert from m_indices, used
    when M <= E) is folded away: the plan path covers every case,
    including all-empty and single-row experts.
  - al.compile_hint / care_padding / multibuffer NPU pipeline options and
    the AIC-core persistent grid-stride loop are dropped; one program per
    output tile, house bmm_w8a8 style.
  - N/K stay runtime arguments (do_not_specialize) so all shapes share
    one compile; tile sizes use the house small-M config (64, 128, 64).
"""

import torch
import triton
import triton.language as tl

_BLOCK_M = 64
_BLOCK_N = 128
_BLOCK_K = 64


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
