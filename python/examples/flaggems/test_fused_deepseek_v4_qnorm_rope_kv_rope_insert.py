import pytest
import torch

from .fused_deepseek_v4_qnorm_rope_kv_rope_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_insert,
)

HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM

RTOL_BF16 = 1.6e-2
ATOL_Q = 1e-4 * HEAD_DIM
ATOL_KV = 1e-2


def _rms_norm_no_weight(x, eps):
    x_f32 = x.float()
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x_f32 * torch.rsqrt(variance + eps)
    return x_normed.to(torch.bfloat16)


def _gptj_rope(x, cos_sin_cache, position_ids):
    rope_dim = x.shape[-1] - NOPE_DIM
    half_rope = rope_dim // 2

    cos = cos_sin_cache[position_ids, :half_rope]
    sin = cos_sin_cache[position_ids, half_rope:]

    if x.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    rope_part = x[..., NOPE_DIM:]
    x_even = rope_part[..., 0::2].float()
    x_odd = rope_part[..., 1::2].float()

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    result = x.clone()
    result[..., NOPE_DIM::2] = out_even.to(torch.bfloat16)
    result[..., NOPE_DIM + 1 :: 2] = out_odd.to(torch.bfloat16)
    return result


def _reference_impl(
    q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, eps, cache_block_size
):
    n_insert = slot_mapping.shape[0]

    q_normed = _rms_norm_no_weight(q, eps)
    q_result = _gptj_rope(q_normed, cos_sin_cache, position_ids)
    q.copy_(q_result)

    kv_roped = _gptj_rope(kv[:n_insert], cos_sin_cache, position_ids[:n_insert])
    for i in range(n_insert):
        slot_id = int(slot_mapping[i].item())
        if slot_id < 0:
            continue
        block_idx = slot_id // cache_block_size
        pos_in_block = slot_id % cache_block_size
        k_cache[block_idx, pos_in_block, :] = kv_roped[i]


def _make_cos_sin_cache(max_pos, rope_dim):
    base = 10000.0
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)
    )
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def _make_inputs(n, h, cache_block_size=16, max_pos=4096):
    q = torch.randn(n, h, HEAD_DIM, dtype=torch.bfloat16, device="cpu")
    kv = torch.randn(n, HEAD_DIM, dtype=torch.bfloat16, device="cpu")
    position_ids = torch.arange(n, dtype=torch.int64, device="cpu")
    slot_mapping = torch.arange(n, dtype=torch.int64, device="cpu")
    num_blocks = (n + cache_block_size - 1) // cache_block_size + 1
    k_cache = torch.zeros(
        num_blocks, cache_block_size, HEAD_DIM, dtype=torch.bfloat16, device="cpu"
    )
    cos_sin_cache = _make_cos_sin_cache(max_pos, ROPE_DIM)
    return q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache


@pytest.mark.parametrize("num_tokens", [1, 4, 17])
@pytest.mark.parametrize("n_heads", [8, 64])
def test_q_path(num_tokens, n_heads):
    torch.manual_seed(0)
    eps, cbs = 1e-6, 16
    q, kv, k_cache, _, position_ids, cos_sin_cache = _make_inputs(
        num_tokens, n_heads, cbs
    )
    slot_dummy = torch.full((num_tokens,), -1, dtype=torch.int64, device="cpu")

    q_ref = q.clone()
    kc_ref = k_cache.clone()
    _reference_impl(
        q_ref, kv, kc_ref, slot_dummy, position_ids, cos_sin_cache, eps, cbs
    )

    q_tri = q.clone()
    kc_tri = k_cache.clone()
    fused_deepseek_v4_qnorm_rope_kv_rope_insert(
        q_tri, kv, kc_tri, slot_dummy, position_ids, cos_sin_cache, eps, cbs
    )

    torch.testing.assert_close(q_tri, q_ref, rtol=RTOL_BF16, atol=ATOL_Q)


@pytest.mark.parametrize("num_tokens", [1, 4, 17])
@pytest.mark.parametrize("block_size", [16, 64])
def test_kv_path(num_tokens, block_size):
    torch.manual_seed(1)
    eps = 1e-6
    q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache = _make_inputs(
        num_tokens, 1, block_size
    )

    q_ref = q.clone()
    kc_ref = k_cache.clone()
    _reference_impl(
        q_ref, kv, kc_ref, slot_mapping, position_ids, cos_sin_cache, eps, block_size
    )

    q_tri = q.clone()
    kc_tri = k_cache.clone()
    fused_deepseek_v4_qnorm_rope_kv_rope_insert(
        q_tri, kv, kc_tri, slot_mapping, position_ids, cos_sin_cache, eps, block_size
    )

    torch.testing.assert_close(kc_tri, kc_ref, rtol=RTOL_BF16, atol=ATOL_KV)


@pytest.mark.parametrize("num_tokens", [1, 4, 17])
@pytest.mark.parametrize("n_heads", [8, 128])
@pytest.mark.parametrize("block_size", [16, 64])
def test_combined(num_tokens, n_heads, block_size):
    torch.manual_seed(2)
    eps = 1e-6
    q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache = _make_inputs(
        num_tokens, n_heads, block_size
    )

    q_ref = q.clone()
    kc_ref = k_cache.clone()
    _reference_impl(
        q_ref, kv, kc_ref, slot_mapping, position_ids, cos_sin_cache, eps, block_size
    )

    q_tri = q.clone()
    kc_tri = k_cache.clone()
    fused_deepseek_v4_qnorm_rope_kv_rope_insert(
        q_tri, kv, kc_tri, slot_mapping, position_ids, cos_sin_cache, eps, block_size
    )

    torch.testing.assert_close(q_tri, q_ref, rtol=RTOL_BF16, atol=ATOL_Q)
    torch.testing.assert_close(kc_tri, kc_ref, rtol=RTOL_BF16, atol=ATOL_KV)
