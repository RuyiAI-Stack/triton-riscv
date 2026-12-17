"""FlagGems CPU benchmark for fused_deepseek_v4_qnorm_rope_kv_rope_insert; extracted from fused_deepseek_v4_qnorm_rope_kv_rope_insert."""

import sys
import torch
from pathlib import Path
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _qnorm_rope_kernel(
    q_ptr,
    position_ids_ptr,
    cos_sin_cache_ptr,
    stride_q_tok,
    stride_q_head,
    stride_cos_sin_pos,
    eps,
    NUM_HEADS: tl.constexpr,
):
    pid = tl.program_id(0)

    # Q path: RMSNorm (no weight) + GPT-J RoPE, one program per (token, head)
    tok_idx = pid // NUM_HEADS
    head_idx = pid % NUM_HEADS
    base = tok_idx * stride_q_tok + head_idx * stride_q_head

    # Load all 512 dims bf16 -> fp32 (single contiguous load).
    # HEAD_DIM=512 hardcoded for DeepSeek-V4
    offs = tl.arange(0, 512)
    x = tl.load(q_ptr + base + offs).to(tl.float32)

    # RMSNorm: rsqrt(mean(x^2) + eps), HEAD_DIM=512 hardcoded
    sq_sum = tl.sum(x * x, axis=0)
    rsqrt_val = 1.0 / tl.sqrt(sq_sum / 512.0 + eps)
    x_normed = x * rsqrt_val

    # GPT-J RoPE on the last 64 dims of the normed head, in-register.
    # HALF_ROPE_DIM=32 hardcoded (ROPE_DIM=64)
    pos = tl.load(position_ids_ptr + tok_idx)
    half_offs = tl.arange(0, 32)
    cos = tl.load(cos_sin_cache_ptr + pos * stride_cos_sin_pos + half_offs)
    sin = tl.load(cos_sin_cache_ptr + pos * stride_cos_sin_pos + 32 + half_offs)

    # NOPE_DIM=448 hardcoded
    rope_even = 448 + half_offs * 2
    rope_odd = rope_even + 1

    # Gather even/odd values from the original input and rescale by rsqrt
    # (keeps the vendor fusion order: rope-on-original * rsqrt, single store)
    x_re = tl.load(q_ptr + base + rope_even).to(tl.float32) * rsqrt_val
    x_ro = tl.load(q_ptr + base + rope_odd).to(tl.float32) * rsqrt_val

    q_out_e = x_re * cos - x_ro * sin
    q_out_o = x_re * sin + x_ro * cos

    # Store: first 448 dims (normed, no RoPE) + rotated rope dims
    # NOPE_DIM=448 hardcoded
    nope_mask = offs < 448
    tl.store(q_ptr + base + offs, x_normed.to(tl.bfloat16), mask=nope_mask)
    tl.store(q_ptr + base + rope_even, q_out_e.to(tl.bfloat16))
    tl.store(q_ptr + base + rope_odd, q_out_o.to(tl.bfloat16))


@triton.jit
def _kv_rope_insert_kernel(
    kv_ptr,
    k_cache_ptr,
    slot_mapping_ptr,
    position_ids_ptr,
    cos_sin_cache_ptr,
    stride_kv_tok,
    stride_cache_block,
    stride_cache_token,
    stride_cos_sin_pos,
    CACHE_BLOCK_SIZE: tl.constexpr,
):
    kv_idx = tl.program_id(0)

    # KV path: GPT-J RoPE + bf16 paged cache insert, one program per token.
    # Negative slots are padding: skip them, cache row keeps its contents.
    slot_id = tl.load(slot_mapping_ptr + kv_idx)
    if slot_id < 0:
        return

    kv_base = kv_idx * stride_kv_tok

    # Load all 512 dims. HEAD_DIM=512 hardcoded
    offs = tl.arange(0, 512)
    kv_data = tl.load(kv_ptr + kv_base + offs)

    # GPT-J RoPE on last 64 dims [448, 512). HALF_ROPE_DIM=32 hardcoded
    pos = tl.load(position_ids_ptr + kv_idx)
    half_offs = tl.arange(0, 32)
    cos = tl.load(cos_sin_cache_ptr + pos * stride_cos_sin_pos + half_offs)
    sin = tl.load(cos_sin_cache_ptr + pos * stride_cos_sin_pos + 32 + half_offs)

    # NOPE_DIM=448 hardcoded
    rope_even = 448 + half_offs * 2
    rope_odd = rope_even + 1

    x_e = tl.load(kv_ptr + kv_base + rope_even).to(tl.float32)
    x_o = tl.load(kv_ptr + kv_base + rope_odd).to(tl.float32)
    out_e = x_e * cos - x_o * sin
    out_o = x_e * sin + x_o * cos

    # Paged cache offset
    block_idx = slot_id // CACHE_BLOCK_SIZE
    pos_in_block = slot_id % CACHE_BLOCK_SIZE
    cache_off = block_idx * stride_cache_block + pos_in_block * stride_cache_token

    # Store NoPE part (first 448 dims, raw bf16) + rotated RoPE part
    # NOPE_DIM=448 hardcoded
    nope_mask = offs < 448
    tl.store(k_cache_ptr + cache_off + offs, kv_data, mask=nope_mask)
    tl.store(k_cache_ptr + cache_off + rope_even, out_e.to(tl.bfloat16))
    tl.store(k_cache_ptr + cache_off + rope_odd, out_o.to(tl.bfloat16))


def fused_deepseek_v4_qnorm_rope_kv_rope_insert(
    q,
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    eps=1e-6,
    cache_block_size=16,
):
    """Fused QNorm+RoPE (Q) and RoPE+Insert (KV), BF16 variant.

    Fuses three operations for DeepSeek-V4 decode-phase inference:
      Q side:  per-head RMSNorm (no weight) + GPT-J RoPE on last 64 dims
      KV side: GPT-J RoPE on last 64 dims + bf16 paged cache insert (all 512
               dims), writing exactly the cache rows selected by slot_mapping

    Args:
        q: [N, H, 512] bfloat16, modified in-place (RMSNorm + RoPE).
        kv: [N, 512] bfloat16, input KV data.
        k_cache: [num_blocks, block_size, 512] bfloat16, paged KV cache.
        slot_mapping: [N_insert] int64, slot indices for cache insertion.
        position_ids: [N] int64, position indices for RoPE.
        cos_sin_cache: [max_pos, 64] float32, precomputed cos||sin cache.
        eps: RMSNorm epsilon (default 1e-6).
        cache_block_size: KV cache page size (default 16).
    """
    N = q.shape[0]
    H = q.shape[1]
    N_ins = slot_mapping.shape[0]

    total_q = N * H
    total = total_q + N_ins

    if total == 0:
        return

    # Upstream runs both paths in one grid-stride kernel whose item space is
    # Q items [0, N*H) followed by KV items; the two paths touch disjoint
    # tensors, so they are launched as two kernels of exact grid size here.
    if total_q > 0:
        _qnorm_rope_kernel[(total_q,)](
            q,
            position_ids,
            cos_sin_cache,
            q.stride(0),
            q.stride(1),
            cos_sin_cache.stride(0),
            eps,
            H,
        )

    if N_ins > 0:
        _kv_rope_insert_kernel[(N_ins,)](
            kv,
            k_cache,
            slot_mapping,
            position_ids,
            cos_sin_cache,
            kv.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            cos_sin_cache.stride(0),
            cache_block_size,
        )


HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM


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
    if bool((slot_mapping < 0).any()):
        valid = slot_mapping >= 0
        slot_mapping = slot_mapping[valid]
        kv_roped = kv_roped[valid]
    k_cache.view(-1, k_cache.size(-1)).index_copy_(0, slot_mapping, kv_roped)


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


def bench_fused_deepseek_v4_qnorm_rope_kv_rope_insert(tokens, heads, block):
    q, kv, cache, slots, positions, trig = _make_inputs(
        tokens, heads, block, max_pos=tokens
    )
    slots = torch.randperm(tokens)
    if block == 32:
        slots[::64] = -1
    cache.fill_(0.25)
    ref_q, out_q = torch.empty_like(q), torch.empty_like(q)
    triton_cache = cache.clone()

    def torch_forward():
        _reference_impl(ref_q, kv, cache, slots, positions, trig, 1e-6, block)
        return ref_q, cache

    def triton_forward():
        fused_deepseek_v4_qnorm_rope_kv_rope_insert(
            out_q, kv, triton_cache, slots, positions, trig, 1e-6, block
        )
        return out_q, triton_cache

    def check_outputs(actual, expected):
        torch.testing.assert_close(actual[0], expected[0], rtol=1.6e-2, atol=0.0512)
        torch.testing.assert_close(actual[1], expected[1], rtol=1.6e-2, atol=1e-2)

    benchmark.compare_providers(
        f"fused_deepseek_v4_qnorm_rope_kv_rope_insert(tokens={tokens}, heads={heads}, block={block})",
        {
            "torch": torch_forward,
            "triton-riscv": triton_forward,
        },
        prepare={
            "torch": lambda: ref_q.copy_(q),
            "triton-riscv": lambda: out_q.copy_(q),
        },
        check=check_outputs,
        rtol=1.6e-2,
        atol=0.0512,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (32768, 4, 16),
        (24576, 8, 32),
        (16384, 16, 16),
    ]:
        bench_fused_deepseek_v4_qnorm_rope_kv_rope_insert(*shape)
