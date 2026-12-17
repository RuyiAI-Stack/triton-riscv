import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def sigmoid_forward(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_f32 = x.to(tl.float32)
    log2e: tl.constexpr = 1.4426950408889634
    tl.store(
        out_ptr + offsets,
        1.0 / (1.0 + tl.math.exp2(-x_f32 * log2e)),
        mask=mask,
    )


def sigmoid(x):
    A_c = x.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    sigmoid_forward[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(x)


def bench_sigmoid(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"sigmoid(shape={shape})",
        {
            "torch": lambda: torch.sigmoid(x),
            "triton-riscv": lambda: sigmoid(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(478150656,), (466944, 1280), (456, 1024, 1537)]:
        bench_sigmoid(shape)
