import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def arccosh_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    COMPUTE_FP32: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Masked lanes load 1.0: arccosh(1.0) == 0.0 keeps the math in-domain.
    x = tl.load(x_ptr + offsets, mask=mask, other=1.0)

    if COMPUTE_FP32:
        y = libdevice.acosh(x.to(tl.float32)).to(x.dtype)
    else:
        y = libdevice.acosh(x)

    tl.store(out_ptr + offsets, y, mask=mask)


def arccosh(x: torch.Tensor):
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

    use_fp32 = x.dtype in (torch.float16, torch.bfloat16)
    BLOCK_SIZE = 1024

    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    arccosh_kernel[grid](
        x_c, out_c, n_elements, COMPUTE_FP32=use_fp32, BLOCK_SIZE=BLOCK_SIZE
    )

    if not out.is_contiguous():
        out.copy_(out_c)

    return out


def bench_arccosh(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(1.125, 3)
    benchmark.compare_providers(
        f"arccosh(shape={shape})",
        {
            "torch": lambda: torch.arccosh(x),
            "triton-riscv": lambda: arccosh(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(59768832,), (58368, 1280), (57, 1024, 1537)]:
        bench_arccosh(shape)
