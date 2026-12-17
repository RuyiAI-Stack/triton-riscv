import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def gelu_none_kernel(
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
    scale: tl.constexpr = 0.7071067811
    out = 0.5 * x * (1.0 + tl.erf(x_f32 * scale))
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def gelu_tanh_kernel(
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
    tanh_arg = x_f32 * 0.79788456 * (1.0 + 0.044715 * x_f32 * x_f32)
    exp2x = tl.exp(2.0 * tanh_arg)
    tanh_val = (exp2x - 1.0) / (exp2x + 1.0)
    out = 0.5 * x * (1.0 + tanh_val)
    tl.store(out_ptr + offsets, out, mask=mask)


def gelu(x, approximate="none"):
    A_c = x.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    if approximate == "tanh":
        gelu_tanh_kernel[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    else:
        gelu_none_kernel[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(x)


def bench_gelu(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"gelu(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.gelu(x),
            "triton-riscv": lambda: gelu(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(146800640,), (143360, 1280), (140, 1024, 1537)]:
        bench_gelu(shape)
