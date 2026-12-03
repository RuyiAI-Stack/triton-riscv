import torch
import triton
import triton.language as tl

# BF16 Paged MQA Logits (fused): multi-head weighted ReLU attention logits
# on a paged KV cache:
#   logits[b*next_n+n, pos] = sum_h( relu(q[b,n,h,:] @ K[pos,:]) * w[row, h] )
# Shape-specialized kernels (_kernel_H32_D128, _kernel_H64_D128) with the
# H/D/block_size constants as source-level literals for zero-constexpr
# dispatch, mirroring the fp8_paged_mqa_logits family layout. Q/K are loaded
# as bf16 and upcast to fp32 before the dot, matching the fp8 sibling module
# on this backend and the reference's float32 matmul.


@triton.jit
def _kernel_H32_D128(
    q_ptr,
    kv_cache_ptr,
    weights_ptr,
    context_lens_ptr,
    block_table_ptr,
    logits_ptr,
    next_n,
    max_ctx,
    stride_bt,
):
    pid_row = tl.program_id(0)
    pid_blk = tl.program_id(1)

    ctx_len = tl.load(context_lens_ptr + pid_row)
    # block_size=64 hardcoded for the H=32 specialization
    kv_pos = pid_blk * 64
    if kv_pos >= ctx_len:
        return

    # H=32, D=128 hardcoded for this specialization
    h_range = tl.arange(0, 32)
    d_range = tl.arange(0, 128)
    # block_size=64 hardcoded
    pos_range = tl.arange(0, 64)

    # Load Q [32, 128] bf16 -> fp32, transpose to [128, 32]
    q_base = pid_row * (32 * 128)
    q_offs = q_base + h_range[:, None] * 128 + d_range[None, :]
    q_block = tl.load(q_ptr + q_offs).to(tl.float32)
    q_t = tl.trans(q_block)

    # Load weights [32] fp32
    w = tl.load(weights_ptr + pid_row * 32 + h_range)

    # Load K [64, 128] bf16 -> fp32 from paged cache
    b_idx = pid_row // next_n
    phys_blk = tl.load(block_table_ptr + b_idx * stride_bt + pid_blk)
    # block_size=64, D=128 hardcoded
    k_offs = phys_blk * (64 * 128) + pos_range[:, None] * 128 + d_range[None, :]
    k_block = tl.load(kv_cache_ptr + k_offs).to(tl.float32)

    # GEMM: K[64,128] @ Q^T[128,32] -> scores[64,32] fp32
    scores = tl.dot(k_block, q_t, out_dtype=tl.float32)

    # ReLU + weighted sum -> logits[64] fp32
    # Workaround: synthesized zero tensor avoids a rank-0 constant src1
    scores = tl.maximum(scores, scores * 0.0)
    logits_val = tl.sum(scores * w[None, :], axis=1)

    # Store (mask only the last partial block)
    out_base = pid_row * max_ctx + kv_pos
    # block_size=64 hardcoded
    if kv_pos + 64 <= ctx_len:
        tl.store(logits_ptr + out_base + pos_range, logits_val)
    else:
        mask = pos_range < (ctx_len - kv_pos)
        tl.store(logits_ptr + out_base + pos_range, logits_val, mask=mask)


# H=64, D=128, block_size=64 — shape constants as source-level literals
@triton.jit
def _kernel_H64_D128(
    q_ptr,
    kv_cache_ptr,
    weights_ptr,
    context_lens_ptr,
    block_table_ptr,
    logits_ptr,
    next_n,
    max_ctx,
    stride_bt,
):
    pid_row = tl.program_id(0)
    pid_blk = tl.program_id(1)

    ctx_len = tl.load(context_lens_ptr + pid_row)
    # block_size=64 hardcoded for the H=64 specialization
    kv_pos = pid_blk * 64
    if kv_pos >= ctx_len:
        return

    # H=64, D=128 hardcoded for this specialization
    h_range = tl.arange(0, 64)
    d_range = tl.arange(0, 128)
    # block_size=64 hardcoded
    pos_range = tl.arange(0, 64)

    # Load Q [64, 128] bf16 -> fp32, transpose to [128, 64]
    q_base = pid_row * (64 * 128)
    q_offs = q_base + h_range[:, None] * 128 + d_range[None, :]
    q_block = tl.load(q_ptr + q_offs).to(tl.float32)
    q_t = tl.trans(q_block)

    # Load weights [64] fp32
    w = tl.load(weights_ptr + pid_row * 64 + h_range)

    # Load K [64, 128] bf16 -> fp32 from paged cache
    b_idx = pid_row // next_n
    phys_blk = tl.load(block_table_ptr + b_idx * stride_bt + pid_blk)
    # block_size=64, D=128 hardcoded
    k_offs = phys_blk * (64 * 128) + pos_range[:, None] * 128 + d_range[None, :]
    k_block = tl.load(kv_cache_ptr + k_offs).to(tl.float32)

    # GEMM: K[64,128] @ Q^T[128,64] -> scores[64,64] fp32
    scores = tl.dot(k_block, q_t, out_dtype=tl.float32)

    # Workaround: synthesized zero tensor avoids a rank-0 constant src1
    scores = tl.maximum(scores, scores * 0.0)
    logits_val = tl.sum(scores * w[None, :], axis=1)

    out_base = pid_row * max_ctx + kv_pos
    # block_size=64 hardcoded
    if kv_pos + 64 <= ctx_len:
        tl.store(logits_ptr + out_base + pos_range, logits_val)
    else:
        mask = pos_range < (ctx_len - kv_pos)
        tl.store(logits_ptr + out_base + pos_range, logits_val, mask=mask)


def bf16_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_table,
    schedule_metadata,
    max_context_len,
    clean_logits=False,
    logits_dtype=torch.float32,
):
    """BF16 Paged MQA Logits — Triton implementation.

    Computes weighted ReLU attention logits on paged KV cache:
      logits[row, pos] = sum_h( relu(q[b,n,h,:] . K[pos,:]) * w[row, h] )

    Args:
        q: [B, next_n, H, D] bfloat16 query tensor.
        kv_cache: [num_blocks, block_size, 1, D] bfloat16 paged KV cache.
        weights: [B*next_n, H] float32 per-head weights.
        context_lens: [B, next_n] int32 context lengths.
        block_table: [B, max_blocks] int32 block table mapping.
        schedule_metadata: [num_sms+1, 2] int32 (unused, kept for API
            compatibility with vLLM).
        max_context_len: Maximum context length.
        clean_logits: If True, set positions beyond context length to -inf.
        logits_dtype: Output dtype (default float32).

    Returns:
        Logits tensor [total_tokens, max_context_len] in logits_dtype.
    """
    B, next_n, H, D = q.shape
    total_tokens = B * next_n

    q_contig = q.contiguous()
    kv_contig = kv_cache.contiguous()
    weights_contig = weights.contiguous()
    context_lens_contig = context_lens.contiguous()
    block_table_contig = block_table.contiguous()

    logits = torch.empty(
        total_tokens,
        max_context_len,
        dtype=logits_dtype,
        device=q.device,
    )

    if total_tokens == 0 or max_context_len == 0:
        return logits

    # block_size=64 hardcoded for both specializations
    num_kv_blocks = (max_context_len + 63) >> 6
    grid = (total_tokens, num_kv_blocks)
    stride_bt = block_table_contig.stride(0)

    # H=32 specialization: num_warps=4 for smaller head count
    # H=64 specialization: num_warps=8 for larger head count
    if H == 32:
        _kernel_H32_D128[grid](
            q_contig,
            kv_contig,
            weights_contig,
            context_lens_contig,
            block_table_contig,
            logits,
            next_n,
            max_context_len,
            stride_bt,
            num_warps=4,
            num_stages=1,
        )
    else:
        _kernel_H64_D128[grid](
            q_contig,
            kv_contig,
            weights_contig,
            context_lens_contig,
            block_table_contig,
            logits,
            next_n,
            max_context_len,
            stride_bt,
            num_warps=8,
            num_stages=1,
        )

    if clean_logits:
        for b in range(B):
            for n in range(next_n):
                row_idx = b * next_n + n
                ctx_len = int(context_lens[b, n].item())
                if ctx_len < max_context_len:
                    logits[row_idx, ctx_len:] = float("-inf")

    return logits
