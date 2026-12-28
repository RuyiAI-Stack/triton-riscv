import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def sgn_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)

    pos = x > 0
    neg = x < 0
    res = pos.to(x.dtype) - neg.to(x.dtype)

    # Propagate NaNs for floating types
    is_nan = x != x
    res = tl.where(is_nan, x, res)

    tl.store(x_ptr + offsets, res, mask=mask)


def sgn_(*args, **kwargs):
    x = None
    if len(args) == 1 and isinstance(args[0], torch.Tensor):
        x = args[0]
    elif "input" in kwargs and isinstance(kwargs["input"], torch.Tensor):
        x = kwargs["input"]
    elif "self" in kwargs and isinstance(kwargs["self"], torch.Tensor):
        x = kwargs["self"]

    if x is None:
        raise TypeError("sgn_ expects a single Tensor argument")

    unsupported = (not x.is_contiguous()) or x.is_complex()
    supported_dtypes = {
        torch.float16,
        torch.float32,
        torch.float64,
        torch.bfloat16,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }
    if unsupported or x.dtype not in supported_dtypes:
        return torch.ops.aten.sgn_(x)

    n_elements = x.numel()
    if n_elements == 0:
        return x

    def grid(META):
        return (triton.cdiv(n_elements, META["BLOCK_SIZE"]),)

    sgn_kernel_[grid](x, n_elements, BLOCK_SIZE=1024)
    return x


def bench_sgn_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"sgn_(shape={shape})",
        {
            "torch": lambda: x_torch.sgn_(),
            "triton-riscv": lambda: sgn_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1310720000,), (1280000, 1280), (1250, 1024, 1537)]:
        bench_sgn_(shape)
