import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def acos_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = libdevice.acos(x.to(tl.float32))
    tl.store(y_ptr + offsets, y, mask=mask)


def acos(x):
    x_c = x.contiguous()
    n_elements = x_c.numel()

    out_dtype = x_c.dtype
    if not out_dtype.is_floating_point:
        out_dtype = torch.float32

    y = torch.empty(x_c.shape, dtype=out_dtype, device=x_c.device)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    acos_kernel[grid](x_c, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y.view_as(x)


def bench_acos(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"acos(shape={shape})",
        {
            "torch": lambda: torch.acos(x),
            "triton-riscv": lambda: acos(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(487587840,), (476160, 1280), (465, 1024, 1537)]:
        bench_acos(shape)
