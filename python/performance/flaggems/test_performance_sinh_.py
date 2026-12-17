import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def sinh_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    y = 0.5 * (tl.exp(x_f32) - tl.exp(-x_f32))
    y_cast = y.to(x.dtype)
    tl.store(x_ptr + offsets, y_cast, mask=mask)


def sinh_(*args, **kwargs):
    x = None
    if args:
        x = args[0]
    else:
        x = kwargs.get("self", kwargs.get("input", None))
    if x is None:
        raise TypeError("sinh_ expected a Tensor as the first argument")

    if not isinstance(x, torch.Tensor):
        raise TypeError("sinh_ expected a torch.Tensor")

    if x.numel() == 0:
        return x

    if not x.is_contiguous():
        raise RuntimeError(
            "sinh_ Triton kernel currently supports only contiguous tensors"
        )

    supported_dtypes = (torch.float16, torch.float32, torch.bfloat16)
    if x.dtype not in supported_dtypes:
        raise RuntimeError(
            f"sinh_ Triton kernel supports dtypes {supported_dtypes}, but got {x.dtype}"
        )

    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    sinh_kernel_[grid](x, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return x


def bench_sinh_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"sinh_(shape={shape})",
        {
            "torch": lambda: x_torch.sinh_(),
            "triton-riscv": lambda: sinh_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(70254592,), (68608, 1280), (67, 1024, 1537)]:
        bench_sinh_(shape)
