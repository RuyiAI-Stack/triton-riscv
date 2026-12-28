import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def atan_kernel(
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
    y = libdevice.atan(x.to(tl.float32))

    tl.store(out_ptr + offsets, y, mask=mask)


def _atan_internal(x: torch.Tensor, out: torch.Tensor):
    n_elements = x.numel()
    if n_elements == 0:
        return out

    x_c = x.contiguous()
    out_c = out if out.is_contiguous() else out.contiguous()

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    atan_kernel[grid](x_c, out_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if not out.is_contiguous():
        out.copy_(out_c)

    return out


def atan(x: torch.Tensor):
    if not x.dtype.is_floating_point:
        result_dtype = torch.float32
        x = x.to(torch.float32)
    else:
        result_dtype = x.dtype

    out = torch.empty_like(x, dtype=result_dtype)
    return _atan_internal(x, out)


def bench_atan(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"atan(shape={shape})",
        {
            "torch": lambda: torch.atan(x),
            "triton-riscv": lambda: atan(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(452984832,), (442368, 1280), (432, 1024, 1537)]:
        bench_atan(shape)
