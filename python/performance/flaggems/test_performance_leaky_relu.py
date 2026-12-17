import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def leaky_relu_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    output = tl.where(x >= 0, x, x * negative_slope)
    tl.store(out_ptr + offsets, output, mask=mask)


def leaky_relu(A, negative_slope=0.01):
    A_c = A.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    if n_elements == 0:
        return out
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    leaky_relu_kernel[grid](
        A_c,
        out,
        n_elements,
        negative_slope,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return out.view_as(A)


def bench_leaky_relu(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"leaky_relu(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.leaky_relu(x),
            "triton-riscv": lambda: leaky_relu(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(162529280,), (158720, 1280), (155, 1024, 1537)]:
        bench_leaky_relu(shape)
