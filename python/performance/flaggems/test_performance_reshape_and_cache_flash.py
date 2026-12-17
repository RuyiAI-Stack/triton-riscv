"""FlagGems CPU benchmark for reshape_and_cache_flash; extracted from reshape_and_cache_flash."""

import sys
import torch
from pathlib import Path
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def reshape_and_cache_flash_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    block_stride,
    key_stride,
    value_stride,
    num_heads,
    head_size,
    block_size,
    k_scale,
    v_scale,
    n: tl.constexpr,
):
    token_idx = tl.program_id(0)
    slot_idx = tl.load(slot_mapping + token_idx)
    if slot_idx < 0:
        return

    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size
    i = tl.arange(0, triton.next_power_of_2(n))
    mask = i < n

    src_key_idx = token_idx * key_stride + i
    src_value_idx = token_idx * value_stride + i
    head_idx = i // head_size
    head_offset = i % head_size
    tgt_key_value_idx = (
        block_idx * block_stride
        + block_offset * num_heads * head_size
        + head_idx * head_size
        + head_offset
    )

    tgt_key = tl.load(key + src_key_idx, mask=mask)
    tgt_value = tl.load(value + src_value_idx, mask=mask)

    # TODO: support fp8 dtype
    tl.store(key_cache + tgt_key_value_idx, tgt_key, mask=mask)
    tl.store(value_cache + tgt_key_value_idx, tgt_value, mask=mask)


def reshape_and_cache_flash(
    key,  # [num_tokens, num_heads, head_size]
    value,  # [num_tokens, num_heads, head_size]
    key_cache,  # [num_blocks, block_size, num_heads, head_size]
    value_cache,  # [num_blocks, block_size, num_heads, head_size]
    slot_mapping,  # [num_tokens]
    kv_cache_dtype,
    k_scale,
    v_scale,
):
    num_tokens = slot_mapping.size(0)
    num_heads = key.size(1)
    head_size = key.size(2)
    block_size = key_cache.size(1)

    key_stride = key.stride(0)
    value_stride = value.stride(0)
    block_stride = key_cache.stride(0)
    assert key_cache.stride(0) == value_cache.stride(0)

    grid = (num_tokens,)
    reshape_and_cache_flash_kernel[grid](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        block_stride,
        key_stride,
        value_stride,
        num_heads,
        head_size,
        block_size,
        k_scale,
        v_scale,
        num_heads * head_size,
    )


def _run_reference(key, value, key_cache, value_cache, slots):
    heads, width = key.shape[-2:]
    if bool((slots < 0).any()):
        valid = slots >= 0
        slots = slots[valid]
        key = key[valid]
        value = value[valid]
    key_cache.view(-1, heads, width).index_copy_(0, slots, key)
    value_cache.view(-1, heads, width).index_copy_(0, slots, value)


def bench_reshape_and_cache_flash(tokens, heads, width, block):
    key = torch.randn(tokens, heads, width, dtype=torch.float32)
    value = torch.randn_like(key)
    slots = torch.randperm(tokens)
    if block != 16:
        slots[::64] = -1
    ref_key = torch.full((tokens // block, block, heads, width), 0.125)
    ref_value = torch.full_like(ref_key, -0.25)
    out_key = ref_key.clone()
    out_value = ref_value.clone()
    scale = torch.tensor(1.0)

    def torch_forward():
        _run_reference(key, value, ref_key, ref_value, slots)
        return ref_key, ref_value

    def triton_forward():
        reshape_and_cache_flash(
            key, value, out_key, out_value, slots, "auto", scale, scale
        )
        return out_key, out_value

    benchmark.compare_providers(
        f"reshape_and_cache_flash(tokens={tokens}, heads={heads}, width={width}, block={block})",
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
        (2621440, 2, 64, 16),
        (655360, 4, 64, 32),
        (327680, 8, 64, 64),
    ]:
        bench_reshape_and_cache_flash(*shape)
