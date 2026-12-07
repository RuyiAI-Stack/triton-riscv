import pytest
import torch

from .stage_deepseek_v4_mega_moe_inputs import stage_deepseek_v4_mega_moe_inputs


def _ceil_to_ue8m0(x):
    bits = x.abs().float().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float32)


def _pack_ue8m0_to_int(x):
    assert x.dtype == torch.float32 and x.size(-1) % 4 == 0
    assert (x.view(torch.int32) & ((1 << 23) - 1) == 0).all()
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


@pytest.mark.parametrize("num_tokens, hidden_size, top_k", [(1, 128, 1), (7, 256, 8)])
def test_stage_deepseek_v4_mega_moe_inputs_accuracy(num_tokens, hidden_size, top_k):
    hidden_states, topk_weights, topk_ids = _make_inputs(num_tokens, hidden_size, top_k)
    ref_x, ref_x_sf, ref_topk_idx, ref_topk_weights = _reference_stage_inputs(
        hidden_states, topk_weights, topk_ids
    )

    x_fp8 = torch.empty_like(ref_x)
    x_sf = torch.empty_like(ref_x_sf)
    topk_idx_out = torch.empty_like(ref_topk_idx)
    topk_weights_out = torch.empty_like(ref_topk_weights)

    stage_deepseek_v4_mega_moe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        x_fp8,
        x_sf,
        topk_idx_out,
        topk_weights_out,
    )

    torch.testing.assert_close(
        x_fp8.view(torch.uint8), ref_x.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(x_sf, ref_x_sf, rtol=0, atol=0)
    torch.testing.assert_close(topk_idx_out, ref_topk_idx, rtol=0, atol=0)
    torch.testing.assert_close(topk_weights_out, ref_topk_weights, rtol=0, atol=0)


def test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size():
    hidden_states, topk_weights, topk_ids = _make_inputs(1, 256, 1)
    bad_hidden_states = hidden_states[:, :129]
    x_fp8 = torch.empty_like(bad_hidden_states, dtype=torch.float8_e4m3fn)
    x_sf = torch.empty((1, 2), dtype=torch.int32)
    topk_idx_out = torch.empty((1, 1), dtype=torch.int64)
    topk_weights_out = torch.empty((1, 1), dtype=torch.float32)

    with pytest.raises(ValueError, match="multiple of 128"):
        stage_deepseek_v4_mega_moe_inputs(
            bad_hidden_states,
            topk_weights,
            topk_ids,
            x_fp8,
            x_sf,
            topk_idx_out,
            topk_weights_out,
        )
