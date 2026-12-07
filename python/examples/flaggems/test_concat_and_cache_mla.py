import random

import pytest
import torch

from .concat_and_cache_mla import concat_and_cache_mla


@pytest.mark.parametrize("kv_lora_rank", [512])
@pytest.mark.parametrize("qk_rope_head_dim", [64])
@pytest.mark.parametrize("num_tokens", [42])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("num_blocks", [8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("seed", [0])
def test_concat_and_cache_mla(
    kv_lora_rank,
    qk_rope_head_dim,
    num_tokens,
    block_size,
    num_blocks,
    dtype,
    seed,
):
    random.seed(seed)
    torch.manual_seed(seed)

    total_slots = num_blocks * block_size
    slot_mapping_lst = random.sample(range(total_slots), num_tokens)
    slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long, device="cpu")

    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device="cpu")
    k_pe = torch.randn(num_tokens, qk_rope_head_dim, dtype=dtype, device="cpu")
    entry_size = kv_lora_rank + qk_rope_head_dim

    scale = torch.tensor(0.1, dtype=torch.float32, device="cpu")
    kv_cache = torch.zeros(
        num_blocks, block_size, entry_size, dtype=dtype, device="cpu"
    )

    ref_cache = torch.zeros_like(kv_cache)
    for i in range(num_tokens):
        slot = slot_mapping[i].item()
        block_idx = slot // block_size
        block_offset = slot % block_size
        ref_cache[block_idx, block_offset, :kv_lora_rank] = kv_c[i]
        ref_cache[block_idx, block_offset, kv_lora_rank:] = k_pe[i]

    concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, "auto", scale)

    torch.testing.assert_close(kv_cache, ref_cache, rtol=0, atol=0)
