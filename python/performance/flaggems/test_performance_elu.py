import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit(do_not_specialize=["alpha", "scale", "input_scale"])
def elu_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    alpha,
    scale,
    input_scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    x_f32 = x.to(tl.float32)
    out = tl.where(
        x > 0,
        scale * input_scale * x,
        scale * alpha * (tl.exp(x_f32 * input_scale) - 1.0),
    )
    tl.store(out_ptr + offsets, out, mask=mask)


def elu(x, alpha=1.0, scale=1.0, input_scale=1.0):
    A_c = x.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    elu_kernel[grid](
        A_c, out, n_elements, alpha, scale, input_scale, BLOCK_SIZE=BLOCK_SIZE
    )
    return out.view_as(x)


def bench_elu(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"elu(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.elu(x),
            "triton-riscv": lambda: elu(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(364904448,), (356352, 1280), (348, 1024, 1537)]:
        bench_elu(shape)
