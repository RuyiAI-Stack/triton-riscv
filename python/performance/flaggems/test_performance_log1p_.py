import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def log1p_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    x_fp32 = x.to(tl.float32)
    y = tl.log(x_fp32 + 1.0)
    y_cast = y.to(x.dtype)

    tl.store(x_ptr + offsets, y_cast, mask=mask)


def log1p_(*args, **kwargs):
    x = None
    if len(args) > 0:
        x = args[0]
    else:
        x = kwargs.get("input", None)

    if x is None:
        raise ValueError(
            "log1p_ expects a tensor as the first argument or keyword 'input'."
        )

    if not isinstance(x, torch.Tensor):
        raise TypeError("log1p_ expects a torch.Tensor as input.")

    if not x.is_contiguous():
        return torch.ops.aten.log1p_(x)
    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        return torch.ops.aten.log1p_(x)

    n_elements = x.numel()
    if n_elements == 0:
        return x

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    log1p_kernel_[grid](x, n_elements, BLOCK_SIZE=1024)
    return x


def bench_log1p_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"log1p_(shape={shape})",
        {
            "torch": lambda: x_torch.log1p_(),
            "triton-riscv": lambda: log1p_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1153433600,), (1126400, 1280), (1100, 1024, 1536)]:
        bench_log1p_(shape)
