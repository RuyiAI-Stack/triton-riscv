from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import math

import torch
import triton
import triton.language as tl


@triton.jit
def reduce_all(a, b):
    return a and b


@triton.jit
def is_all_true_kernel_1(
    inp,
    mid,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < n_elements
    # Load bool values, use True (1) as the "other" value for masked elements
    inp_val = tl.load(inp_ptrs, mask=mask, other=1).to(tl.int1)
    all_val = tl.reduce(inp_val, axis=0, combine_fn=reduce_all)
    mid_ptr = mid + pid
    tl.store(mid_ptr, all_val)


@triton.jit
def is_all_true_kernel_2(mid, out, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < MID_SIZE
    mid_val = tl.load(mid_ptrs, mask=mask, other=1).to(tl.int1)
    all_val = tl.reduce(mid_val, axis=0, combine_fn=reduce_all)
    tl.store(out, all_val)


def _is_all_true(inp):
    # _is_all_true only accepts bool tensors
    assert inp.dtype == torch.bool, "Input tensor must be of type bool"

    n_elements = inp.numel()

    # Handle empty tensor case: all() of empty set is True (vacuous truth)
    if n_elements == 0:
        return torch.tensor(True, dtype=torch.bool, device=inp.device)

    block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
    mid_size = triton.cdiv(n_elements, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    mid = torch.empty((mid_size,), dtype=torch.bool, device=inp.device)
    out = torch.empty([], dtype=torch.bool, device=inp.device)

    is_all_true_kernel_1[(mid_size,)](inp, mid, n_elements, BLOCK_SIZE=block_size)
    is_all_true_kernel_2[(1,)](mid, out, mid_size, BLOCK_MID=block_mid)

    return out


def bench__is_all_true(shape, pattern):
    if math.prod(shape) > 2**31 - 1:
        raise ValueError(
            "size exceeds the original kernel's signed 32-bit element offsets"
        )
    x = torch.full(shape, pattern != "all_false", dtype=torch.bool)
    if pattern == "one_false":
        x.view(-1)[-1] = False
    benchmark.compare_providers(
        f"_is_all_true({shape}, {pattern})",
        {"torch": lambda: torch.all(x), "triton-riscv": lambda: _is_all_true(x)},
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape, pattern in [
        ((1850000000,), "all_true"),
        ((1920000, 1024), "one_false"),
        ((1280, 1024, 1600), "all_false"),
    ]:
        bench__is_all_true(shape, pattern)
