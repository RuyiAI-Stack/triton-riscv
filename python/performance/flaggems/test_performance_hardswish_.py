import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def hardswish_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    three = 3.0
    six = 6.0
    zero = 0.0

    tmp = x + three
    tmp = tl.maximum(tmp, zero)
    tmp = tl.minimum(tmp, six)
    y = x * (tmp / six)

    tl.store(x_ptr + offsets, y, mask=mask)


def hardswish_(*args, **kwargs):
    if len(args) >= 1:
        x = args[0]
    else:
        x = kwargs.get("input", kwargs.get("self", None))

    if x is None:
        raise ValueError("hardswish_: expected a Tensor as the first argument")
    if not isinstance(x, torch.Tensor):
        raise TypeError("hardswish_: expected a Tensor")
    if not x.is_floating_point():
        raise TypeError("hardswish_: expected a floating point tensor")

    orig = x
    x_work = x if x.is_contiguous() else x.contiguous()

    n_elements = x_work.numel()
    if n_elements == 0:
        return orig

    BLOCK_SIZE = 1024

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    hardswish_kernel_[grid](x_work, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if x_work.data_ptr() != orig.data_ptr():
        orig.copy_(x_work)

    return orig


def bench_hardswish_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"hardswish_(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.hardswish(x_torch, inplace=True),
            "triton-riscv": lambda: hardswish_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1310720000,), (1280000, 1280), (1250, 1024, 1537)]:
        bench_hardswish_(shape)
