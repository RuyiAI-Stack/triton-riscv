"""FlagGems CPU benchmark for stage_deepseek_v4_mega_moe_inputs; extracted from stage_deepseek_v4_mega_moe_inputs."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _stage_moe_quant_kernel(
    hidden_states_ptr,
    x_fp8_ptr,
    x_sf_ptr,
    hidden_stride_m,
    hidden_stride_k,
    x_stride_m,
    x_stride_k,
    x_sf_stride_m,
    x_sf_stride_k,
    hidden_size,
    GROUP_K: tl.constexpr,  # 32: quant granularity
    NUM_GROUPS: tl.constexpr,  # 4: groups packed into one int32 scale word
    BLOCK_K: tl.constexpr,  # 128: hidden dims covered per program
):
    token_id = tl.program_id(0)
    k_block_id = tl.program_id(1)

    g = tl.arange(0, NUM_GROUPS)
    k = tl.arange(0, GROUP_K)
    k_offsets = k_block_id * BLOCK_K + g[:, None] * GROUP_K + k[None, :]
    k_mask = k_offsets < hidden_size
    hidden = tl.load(
        hidden_states_ptr + token_id * hidden_stride_m + k_offsets * hidden_stride_k,
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)

    # Per-group amax clamped to 1e-4, then UE8M0 scale: round amax/448 up to
    # the next exponent (exact powers of two stay put), clamped to [1, 254].
    amax = tl.maximum(tl.max(tl.abs(hidden), axis=1), 1.0e-4)

    scale = amax / 448.0
    scale_bits = scale.to(tl.int32, bitcast=True)
    scale_exp = ((scale_bits >> 23) & 0xFF) + tl.where(
        (scale_bits & 0x7FFFFF) != 0, 1, 0
    )
    scale_exp = tl.minimum(tl.maximum(scale_exp, 1), 254)
    rounded_scale = (scale_exp << 23).to(tl.float32, bitcast=True)

    # Divide by the power-of-two scale (exact in fp32) and convert to FP8.
    # This backend cannot address FP8 pointers, so the FP8 payload is stored
    # through a uint8 view as a bitcast, as in concat_and_cache_mla.
    scaled = hidden * (1.0 / rounded_scale)[:, None]
    fp8 = scaled.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(
        x_fp8_ptr + token_id * x_stride_m + k_offsets * x_stride_k,
        fp8,
        mask=k_mask,
    )

    # Pack the 4 UE8M0 exponent bytes of this 128-dim block into one int32,
    # group 0 in the low byte (little-endian, matching the reference pack).
    packed_scale = tl.sum(scale_exp << (g * 8), axis=0).to(tl.int32)
    tl.store(
        x_sf_ptr + token_id * x_sf_stride_m + k_block_id * x_sf_stride_k,
        packed_scale,
    )


@triton.jit
def _stage_moe_topk_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    topk_idx_out_ptr,
    topk_weights_out_ptr,
    topk_ids_stride_m,
    topk_ids_stride_k,
    topk_weights_stride_m,
    topk_weights_stride_k,
    topk_idx_stride_m,
    topk_idx_stride_k,
    topk_weights_out_stride_m,
    topk_weights_out_stride_k,
    top_k,
    BLOCK_TOPK: tl.constexpr,
):
    token_id = tl.program_id(0)

    topk_offsets = tl.arange(0, BLOCK_TOPK)
    topk_mask = topk_offsets < top_k

    ids = tl.load(
        topk_ids_ptr + token_id * topk_ids_stride_m + topk_offsets * topk_ids_stride_k,
        mask=topk_mask,
        other=0,
    ).to(tl.int64)
    tl.store(
        topk_idx_out_ptr
        + token_id * topk_idx_stride_m
        + topk_offsets * topk_idx_stride_k,
        ids,
        mask=topk_mask,
    )

    weights = tl.load(
        topk_weights_ptr
        + token_id * topk_weights_stride_m
        + topk_offsets * topk_weights_stride_k,
        mask=topk_mask,
        other=0.0,
    )
    tl.store(
        topk_weights_out_ptr
        + token_id * topk_weights_out_stride_m
        + topk_offsets * topk_weights_out_stride_k,
        weights,
        mask=topk_mask,
    )


def stage_deepseek_v4_mega_moe_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
) -> None:
    """Stage MegaMoE inputs: per-32-group FP8 quantization with UE8M0 scales.

    Quantizes hidden_states groupwise (gran 32) to float8_e4m3fn with the
    scale rounded up to a power of two, packs 4 scale exponents per int32
    (group 0 in the low byte), and widens/copy the top-k routing tables.

    Args:
        hidden_states: [num_tokens, hidden_size] bfloat16, hidden_size a
            multiple of 128.
        topk_weights: [num_tokens, top_k] float32.
        topk_ids: [num_tokens, top_k] int32.
        x_fp8: [num_tokens, hidden_size] float8_e4m3fn output.
        x_sf: [num_tokens, hidden_size // 128] int32 output, packed scales.
        topk_idx_out: [num_tokens, top_k] int64 output.
        topk_weights_out: [num_tokens, top_k] float32 output.
    """
    num_tokens, hidden_size = hidden_states.shape
    if num_tokens == 0:
        return
    if hidden_size % 128 != 0:
        raise ValueError(
            "DeepSeek V4 MegaMoE input staging requires hidden_size to be "
            "a multiple of 128."
        )
    top_k = topk_ids.shape[1]
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "DeepSeek V4 MegaMoE input staging requires topk_weights and "
            "topk_ids to have the same shape."
        )

    # Upstream runs one kernel where the k_block_id == 0 program also copies
    # the top-k tables; the copies are independent of the quantization, so
    # they run as a separate exact-grid kernel here.
    block_k = 128
    grid = (num_tokens, triton.cdiv(hidden_size, block_k))
    _stage_moe_quant_kernel[grid](
        hidden_states,
        x_fp8.view(torch.uint8),
        x_sf,
        hidden_states.stride(0),
        hidden_states.stride(1),
        x_fp8.stride(0),
        x_fp8.stride(1),
        x_sf.stride(0),
        x_sf.stride(1),
        hidden_size,
        GROUP_K=32,
        NUM_GROUPS=block_k // 32,
        BLOCK_K=block_k,
    )

    block_topk = triton.next_power_of_2(top_k)
    _stage_moe_topk_kernel[(num_tokens,)](
        topk_ids,
        topk_weights,
        topk_idx_out,
        topk_weights_out,
        topk_ids.stride(0),
        topk_ids.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        topk_idx_out.stride(0),
        topk_idx_out.stride(1),
        topk_weights_out.stride(0),
        topk_weights_out.stride(1),
        top_k,
        BLOCK_TOPK=block_topk,
    )


def _ceil_to_ue8m0(x):
    bits = x.abs().float().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float32)


def _pack_ue8m0_to_int(x):
    assert x.dtype == torch.float32 and x.size(-1) % 4 == 0
    return (x.view(torch.int32) >> 23).to(torch.uint8).view(torch.int32)


def _reference_stage_inputs(hidden_states, topk_weights, topk_ids):
    num_tokens, hidden_size = hidden_states.shape
    gran_k = 32
    x_view = hidden_states.view(num_tokens, hidden_size // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).clamp(1e-4)
    scales = _ceil_to_ue8m0(x_amax / 448.0)
    x_fp8 = (x_view * (1.0 / scales.unsqueeze(2))).to(torch.float8_e4m3fn)
    x_fp8 = x_fp8.view(num_tokens, hidden_size).contiguous()
    x_sf = _pack_ue8m0_to_int(scales)
    return x_fp8, x_sf, topk_ids.to(torch.int64), topk_weights.clone()


def _make_inputs(num_tokens, hidden_size, top_k):
    torch.manual_seed(0)
    hidden_states = (
        torch.randn(num_tokens, hidden_size, dtype=torch.float32) * 17.0
    ).to(torch.bfloat16)
    if num_tokens >= 3 and hidden_size >= 96:
        hidden_states[0, :32] = 0
        hidden_states[1, 32:64] = 1.0e-6
        hidden_states[2, 64:96] = -1.0e-6

    topk_ids = torch.randint(0, 256, (num_tokens, top_k), dtype=torch.int32)
    topk_weights = torch.randn(num_tokens, top_k, dtype=torch.float32)
    return hidden_states, topk_weights, topk_ids


def bench_stage_deepseek_v4_mega_moe_inputs(tokens, width, top_k):
    x, weights, ids = _make_inputs(tokens, width, top_k)

    def torch_forward():
        packed, scales, indices, output_weights = _reference_stage_inputs(
            x, weights, ids
        )
        return packed.view(torch.uint8), scales, indices, output_weights

    def triton_forward():
        packed = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scales = torch.empty((tokens, width // 128), dtype=torch.int32)
        indices = torch.empty_like(ids, dtype=torch.int64)
        output_weights = torch.empty_like(weights)
        stage_deepseek_v4_mega_moe_inputs(
            x, weights, ids, packed, scales, indices, output_weights
        )
        return packed.view(torch.uint8), scales, indices, output_weights

    benchmark.compare_providers(
        f"stage_deepseek_v4_mega_moe_inputs(tokens={tokens}, width={width}, top_k={top_k})",
        {
            "torch": lambda: torch_forward(),
            "triton-riscv": lambda: triton_forward(),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (65536, 2048, 8),
        (32768, 4096, 4),
        (24576, 6144, 16),
    ]:
        bench_stage_deepseek_v4_mega_moe_inputs(*shape)
