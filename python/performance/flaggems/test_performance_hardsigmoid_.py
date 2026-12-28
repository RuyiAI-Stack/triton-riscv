import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def hardsigmoid_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # hardsigmoid(x) = clamp(x/6 + 0.5, 0, 1) in fp32. PyTorch's clamp
    # propagates NaN while tl.maximum/tl.minimum drop it, so NaN is restored.
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    y = xf * (1.0 / 6.0) + 0.5
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    y = tl.where(xf != xf, xf, y)

    tl.store(x_ptr + offsets, y.to(x.dtype), mask=mask)


def hardsigmoid_(*args, **kwargs):
    x = None
    if len(args) > 0 and isinstance(args[0], torch.Tensor):
        x = args[0]
    else:
        for key in ("input", "self", "x"):
            val = kwargs.get(key, None)
            if isinstance(val, torch.Tensor):
                x = val
                break
    if x is None:
        raise ValueError("hardsigmoid_: expected a Tensor as the first argument")

    if x.dtype == torch.float64:
        # The kernel computes in fp32; keep full fp64 precision via torch.
        out = torch.nn.functional.hardsigmoid(x)
        x.copy_(out)
        return x

    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return torch.ops.aten.hardsigmoid_(x)

    x_c = x.contiguous()
    n_elements = x_c.numel()
    if n_elements == 0:
        return x

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    hardsigmoid_kernel_[grid](x_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if x_c.data_ptr() != x.data_ptr():
        x.copy_(x_c)
    return x


def bench_hardsigmoid_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"hardsigmoid_(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.hardsigmoid(x_torch, inplace=True),
            "triton-riscv": lambda: hardsigmoid_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1310720000,), (1280000, 1280), (1250, 1024, 1537)]:
        bench_hardsigmoid_(shape)
