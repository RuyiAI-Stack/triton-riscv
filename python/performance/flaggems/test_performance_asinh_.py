import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def asinh_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_FP32: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    if COMPUTE_FP32:
        x32 = x.to(tl.float32)
        abs_x = tl.abs(x32)
        y32 = tl.log(abs_x + tl.sqrt(abs_x * abs_x + 1.0))
        y32 = tl.where(x32 < 0.0, -y32, y32)
        y = y32.to(x.dtype)
    else:
        abs_x = tl.abs(x)
        y = tl.log(abs_x + tl.sqrt(abs_x * abs_x + 1.0))
        y = tl.where(x < 0.0, -y, y)

    tl.store(x_ptr + offsets, y, mask=mask)


def asinh_(*args, **kwargs):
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
        raise ValueError("asinh_: expected a Tensor as the first argument")

    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        return torch.ops.aten.asinh_(x)

    BLOCK_SIZE = 1024
    COMPUTE_FP32 = x.dtype in (torch.float16, torch.bfloat16)

    if x.is_contiguous():
        n_elements = x.numel()

        def grid(meta):
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        asinh_kernel_[grid](
            x, n_elements, BLOCK_SIZE=BLOCK_SIZE, COMPUTE_FP32=COMPUTE_FP32
        )
        return x
    else:
        y = x.contiguous()
        n_elements = y.numel()

        def grid(meta):
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        asinh_kernel_[grid](
            y, n_elements, BLOCK_SIZE=BLOCK_SIZE, COMPUTE_FP32=COMPUTE_FP32
        )
        x.copy_(y)
        return x


def bench_asinh_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"asinh_(shape={shape})",
        {
            "torch": lambda: x_torch.asinh_(),
            "triton-riscv": lambda: asinh_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (66170752,),
        (40960, 1280),
        (40, 1024, 1537),
    ]:
        bench_asinh_(shape)
