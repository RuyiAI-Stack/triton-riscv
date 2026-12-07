import math

import pytest
import torch

from .bf16_paged_mqa_logits import bf16_paged_mqa_logits

HEAD_DIM = 128
BLOCK_SIZE = 64

TEST_SHAPES = [
    (1, 1, 32, 64),
    (1, 1, 32, 256),
    (1, 1, 32, 1024),
    (4, 1, 32, 256),
    (4, 2, 32, 128),
    (1, 1, 64, 128),
    (4, 1, 64, 256),
    (1, 1, 32, 100),
    (4, 1, 64, 100),
]


def _ceil_div(a, b):
    return (a + b - 1) // b


def _make_inputs(B, next_n, H, ctx_len):
    torch.manual_seed(42)
    q = torch.randn(B, next_n, H, HEAD_DIM, dtype=torch.bfloat16, device="cpu")
    weights = torch.randn(B * next_n, H, dtype=torch.float32, device="cpu").abs()
    context_lens = torch.full((B, next_n), ctx_len, dtype=torch.int32, device="cpu")

    num_blocks_per_seq = _ceil_div(ctx_len, BLOCK_SIZE)
    total_blocks = B * num_blocks_per_seq + 10
    kv_cache = torch.randn(
        total_blocks, BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.bfloat16, device="cpu"
    )

    block_table = torch.zeros(B, num_blocks_per_seq, dtype=torch.int32, device="cpu")
    for b in range(B):
        for i in range(num_blocks_per_seq):
            block_table[b, i] = b * num_blocks_per_seq + i

    schedule_meta = torch.zeros(2, 2, dtype=torch.int32, device="cpu")
    return q, kv_cache, weights, context_lens, block_table, schedule_meta


def _reference(q, kv_cache, weights, context_lens, block_table, max_context_len):
    B, next_n, H, _ = q.shape
    total_tokens = B * next_n
    logits = torch.zeros(total_tokens, max_context_len, dtype=torch.float32)
    for b in range(B):
        for n in range(next_n):
            row = b * next_n + n
            ctx_len = int(context_lens[b, n].item())
            q_row = q[b, n]
            for blk_idx in range(_ceil_div(ctx_len, BLOCK_SIZE)):
                phys_blk = int(block_table[b, blk_idx].item())
                start_pos = blk_idx * BLOCK_SIZE
                end_pos = min(start_pos + BLOCK_SIZE, ctx_len)
                num_pos = end_pos - start_pos
                k_block = kv_cache[phys_blk, :num_pos, 0, :]
                scores = torch.mm(k_block.float(), q_row.float().t())
                scores = torch.relu(scores)
                w = weights[row]
                logits[row, start_pos:end_pos] = (scores * w.unsqueeze(0)).sum(dim=1)
    return logits


@pytest.mark.parametrize("B, next_n, H, ctx_len", TEST_SHAPES)
def test_bf16_paged_mqa_logits(B, next_n, H, ctx_len):
    q, kv_cache, weights, context_lens, block_table, schedule_meta = _make_inputs(
        B, next_n, H, ctx_len
    )

    tri = bf16_paged_mqa_logits(
        q=q,
        kv_cache=kv_cache,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_metadata=schedule_meta,
        max_context_len=ctx_len,
        clean_logits=False,
    )
    ref = _reference(q, kv_cache, weights, context_lens, block_table, ctx_len)

    atol = 1e-4 * HEAD_DIM * math.sqrt(H)
    rtol = 1.6e-2
    total_tokens = B * next_n
    ctx_flat = context_lens.reshape(-1)[:total_tokens]
    for row in range(total_tokens):
        cl = int(ctx_flat[row].item())
        if cl == 0:
            continue
        torch.testing.assert_close(tri[row, :cl], ref[row, :cl], rtol=rtol, atol=atol)


def test_bf16_paged_mqa_logits_variable_ctx():
    B, next_n, H = 4, 1, 32
    ctx_list = [64, 128, 256, 512]
    max_ctx = max(ctx_list)

    torch.manual_seed(123)
    q = torch.randn(B, next_n, H, HEAD_DIM, dtype=torch.bfloat16, device="cpu")
    weights = torch.randn(B * next_n, H, dtype=torch.float32, device="cpu").abs()
    context_lens = torch.tensor(
        [[c] for c in ctx_list], dtype=torch.int32, device="cpu"
    )

    max_blocks = _ceil_div(max_ctx, BLOCK_SIZE)
    total_blocks = B * max_blocks + 5
    kv_cache = torch.randn(
        total_blocks, BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.bfloat16, device="cpu"
    )

    block_table = torch.zeros(B, max_blocks, dtype=torch.int32, device="cpu")
    c = 0
    for b in range(B):
        nb = _ceil_div(ctx_list[b], BLOCK_SIZE)
        for i in range(nb):
            block_table[b, i] = c
            c += 1

    schedule_meta = torch.zeros(2, 2, dtype=torch.int32, device="cpu")

    tri = bf16_paged_mqa_logits(
        q=q,
        kv_cache=kv_cache,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_metadata=schedule_meta,
        max_context_len=max_ctx,
        clean_logits=False,
    )
    ref = _reference(q, kv_cache, weights, context_lens, block_table, max_ctx)

    atol = 1e-4 * HEAD_DIM * math.sqrt(H)
    rtol = 1.6e-2
    for b in range(B):
        cl = ctx_list[b]
        torch.testing.assert_close(tri[b, :cl], ref[b, :cl], rtol=rtol, atol=atol)
