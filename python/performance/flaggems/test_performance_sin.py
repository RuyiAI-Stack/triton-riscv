import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def sin_kernel(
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
    y = tl.sin(x.to(tl.float32))
    tl.store(y_ptr + offsets, y, mask=mask)


def sin(A):
    A_c = A.contiguous()
    n_elements = A_c.numel()
    y = torch.empty_like(A_c)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    sin_kernel[grid](A_c, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return y.view_as(A)


def bench_sin(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"sin(shape={shape})",
        {
            "torch": lambda: torch.sin(x),
            "triton-riscv": lambda: sin(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(421527552,), (411648, 1280), (402, 1024, 1537)]:
        bench_sin(shape)
