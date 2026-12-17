import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def cosh_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_fp32 = x.to(tl.float32)
    out = 0.5 * (tl.exp(x_fp32) + tl.exp(-x_fp32))
    tl.store(out_ptr + offsets, out, mask=mask)


def cosh(A):
    if not A.dtype.is_floating_point:
        result_dtype = torch.float32
    else:
        result_dtype = A.dtype
    A_c = A.contiguous()
    out = torch.empty_like(A_c, dtype=result_dtype)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    cosh_kernel[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(A)


def bench_cosh(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"cosh(shape={shape})",
        {
            "torch": lambda: torch.cosh(x),
            "triton-riscv": lambda: cosh(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(106954752,), (104448, 1280), (102, 1024, 1537)]:
        bench_cosh(shape)
