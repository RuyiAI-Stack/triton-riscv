import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def reciprocal_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, 1.0 / x.to(tl.float32), mask=mask)


def reciprocal(A):
    A_c = A.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    reciprocal_kernel[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(A)


def bench_reciprocal(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.125, 2)
    benchmark.compare_providers(
        f"reciprocal(shape={shape})",
        {
            "torch": lambda: torch.reciprocal(x),
            "triton-riscv": lambda: reciprocal(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(553648128,), (540672, 1280), (528, 1024, 1537)]:
        bench_reciprocal(shape)
