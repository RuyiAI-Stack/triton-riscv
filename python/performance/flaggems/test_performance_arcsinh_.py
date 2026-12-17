import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def arcsinh_kernel_(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    x32 = x.to(tl.float32)
    x2 = x32 * x32
    tmp = tl.sqrt(x2 + 1.0)
    y32 = tl.log(x32 + tmp)
    y = y32.to(x.dtype)

    tl.store(x_ptr + offsets, y, mask=mask)


def arcsinh_(*args, **kwargs):
    if len(args) == 0:
        raise TypeError("arcsinh_ expected at least 1 argument (a Tensor)")
    x = args[0]
    if not isinstance(x, torch.Tensor):
        raise TypeError("arcsinh_ expected a torch.Tensor as the first argument")

    if (not x.is_contiguous()) or (not x.dtype.is_floating_point):
        torch.ops.aten.arcsinh_(x)
        return x

    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, 1024),)
    arcsinh_kernel_[grid](x, n_elements, BLOCK_SIZE=1024)
    return x


def bench_arcsinh_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"arcsinh_(shape={shape})",
        {
            "torch": lambda: x_torch.arcsinh_(),
            "triton-riscv": lambda: arcsinh_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(67108864,), (65536, 1280), (64, 1024, 1537)]:
        bench_arcsinh_(shape)
