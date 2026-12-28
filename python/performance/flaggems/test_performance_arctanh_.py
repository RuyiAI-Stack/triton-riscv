import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def arctanh_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_IN_FP32: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    if COMPUTE_IN_FP32:
        xf = x.to(tl.float32)
        num = 1.0 + xf
        den = 1.0 - xf
        val = 0.5 * tl.log(num / den)
        y = val.to(x.dtype)
    else:
        xf = x
        num = 1.0 + xf
        den = 1.0 - xf
        val = 0.5 * tl.log(num / den)
        y = val

    tl.store(x_ptr + offsets, y, mask=mask)


def arctanh_(*args, **kwargs):
    x = None
    if len(args) >= 1 and isinstance(args[0], torch.Tensor):
        x = args[0]
    else:
        x = kwargs.get("input", kwargs.get("self", None))
    if not isinstance(x, torch.Tensor):
        raise TypeError("arctanh_ expects a single Tensor argument")

    if not x.is_contiguous():
        raise ValueError("Input tensor must be contiguous")
    if not x.is_floating_point():
        raise TypeError("arctanh_ only supports floating point tensors")

    n_elements = x.numel()
    if n_elements == 0:
        return x

    use_fp32 = x.dtype in (torch.float16, torch.bfloat16)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    arctanh_kernel_[grid](
        x, n_elements, BLOCK_SIZE=BLOCK_SIZE, COMPUTE_IN_FP32=use_fp32
    )
    return x


def bench_arctanh_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"arctanh_(shape={shape})",
        {
            "torch": lambda: x_torch.arctanh_(),
            "triton-riscv": lambda: arctanh_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(916455424,), (894976, 1280), (874, 1024, 1537)]:
        bench_arctanh_(shape)
