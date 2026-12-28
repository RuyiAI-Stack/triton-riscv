import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def deg2rad_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = (x * 0.017453292519943295).to(x.dtype)

    tl.store(out_ptr + offsets, y, mask=mask)


def deg2rad(x: torch.Tensor):
    if not x.dtype.is_floating_point:
        out = torch.empty_like(x, dtype=torch.float32)
        x = x.to(torch.float32)
    else:
        out = torch.empty_like(x)

    n_elements = x.numel()
    if n_elements == 0:
        return out

    x_c = x.contiguous()
    out_c = out if out.is_contiguous() else out.contiguous()

    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    deg2rad_kernel[grid](x_c, out_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if not out.is_contiguous():
        out.copy_(out_c)

    return out


def bench_deg2rad(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"deg2rad(shape={shape})",
        {
            "torch": lambda: torch.deg2rad(x),
            "triton-riscv": lambda: deg2rad(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(574619648,), (561152, 1280), (548, 1024, 1537)]:
        bench_deg2rad(shape)
