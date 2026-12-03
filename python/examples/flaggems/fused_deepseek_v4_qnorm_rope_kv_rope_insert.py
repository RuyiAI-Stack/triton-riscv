# Ported from FlagOpen/FlagGems 199f594eb9,
# src/flag_gems/fused/fused_deepseek_v4_qnorm_rope_kv_rope_insert.py.
import triton
import triton.language as tl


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
