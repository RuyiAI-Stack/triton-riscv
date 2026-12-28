import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _absolute_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    zero = x * 0
    is_neg = x < zero
    y = tl.where(is_neg, -x, x)
    tl.store(out_ptr + offsets, y, mask=mask)


@triton.jit
def _absolute_complex_kernel(
    ri_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    base = offsets * 2
    re = tl.load(ri_ptr + base, mask=mask)
    im = tl.load(ri_ptr + base + 1, mask=mask)
    y = tl.sqrt(re * re + im * im)
    tl.store(out_ptr + offsets, y, mask=mask)


def absolute(input: torch.Tensor):
    x = input.contiguous()
    n_elements = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    if x.is_complex():
        ri = torch.view_as_real(x).contiguous()
        out_dtype = x.real.dtype
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        _absolute_complex_kernel[grid](ri, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
    else:
        out = torch.empty_like(x)
        _absolute_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def bench_absolute(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"absolute(shape={shape})",
        {
            "torch": lambda: torch.absolute(x),
            "triton-riscv": lambda: absolute(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (595879296,),
        (351232, 1280),
        (343, 1024, 1537),
    ]:
        bench_absolute(shape)
