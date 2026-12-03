import pytest
import torch

from .reshape_and_cache_flash import reshape_and_cache_flash


def _run_reference(key, value, key_cache, value_cache, slot_mapping):
    num_heads = key.shape[1]
    head_size = key.shape[2]
    flat_key = key_cache.view(-1, num_heads * head_size)
    flat_value = value_cache.view(-1, num_heads * head_size)
    for t in range(slot_mapping.shape[0]):
        slot = int(slot_mapping[t].item())
        if slot < 0:
            continue
        flat_key[slot] = key[t].reshape(-1)
        flat_value[slot] = value[t].reshape(-1)


@pytest.mark.parametrize(
    "num_tokens, num_heads, head_size, block_size, num_blocks, dtype",
    [
        (8, 2, 64, 16, 8, torch.float32),
        (42, 4, 32, 16, 16, torch.float32),
        (17, 8, 128, 32, 4, torch.float32),
        (33, 2, 64, 16, 8, torch.bfloat16),
    ],
)
def test_reshape_and_cache_flash(
    num_tokens, num_heads, head_size, block_size, num_blocks, dtype
):
    torch.manual_seed(0)
    key = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cpu")
    value = torch.randn(num_tokens, num_heads, head_size, dtype=dtype, device="cpu")
    key_cache = torch.zeros(
        num_blocks, block_size, num_heads, head_size, dtype=dtype, device="cpu"
    )
    value_cache = torch.zeros_like(key_cache)

    total_slots = num_blocks * block_size
    slot_mapping = torch.randint(
        0, total_slots, (num_tokens,), dtype=torch.int64, device="cpu"
    )

    ref_key = key_cache.clone()
    ref_value = value_cache.clone()
    _run_reference(key, value, ref_key, ref_value, slot_mapping)

    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", k_scale, v_scale
    )

    torch.testing.assert_close(key_cache, ref_key, rtol=0, atol=0)
    torch.testing.assert_close(value_cache, ref_value, rtol=0, atol=0)


def test_reshape_and_cache_flash_negative_slot_skipped():
    torch.manual_seed(0)
    num_tokens, num_heads, head_size, block_size, num_blocks = 8, 2, 64, 16, 8
    key = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.float32, device="cpu"
    )
    value = torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.float32, device="cpu"
    )
    key_cache = torch.randn(
        num_blocks, block_size, num_heads, head_size, dtype=torch.float32, device="cpu"
    )
    value_cache = torch.randn_like(key_cache)

    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device="cpu")
    slot_mapping[0] = -1

    ref_key = key_cache.clone()
    ref_value = value_cache.clone()
    _run_reference(key, value, ref_key, ref_value, slot_mapping)

    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", k_scale, v_scale
    )

    # slot -1 is a padding slot: the cache row it would have hit stays intact
    assert torch.equal(
        key_cache.view(-1, num_heads * head_size)[0],
        ref_key.view(-1, num_heads * head_size)[0],
    )
    torch.testing.assert_close(key_cache, ref_key, rtol=0, atol=0)
    torch.testing.assert_close(value_cache, ref_value, rtol=0, atol=0)
