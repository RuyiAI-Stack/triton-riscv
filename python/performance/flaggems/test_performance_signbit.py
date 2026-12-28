import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def signbit_kernel(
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

    if tl.constexpr(x.dtype.is_fp32()):
        xi32 = x.to(tl.int32, bitcast=True)
        result = xi32 < 0
    elif tl.constexpr(x.dtype.is_fp16()):
        xi16 = x.to(tl.int16, bitcast=True)
        result = xi16 < 0
    elif tl.constexpr(x.dtype.is_bf16()):
        xi16 = x.to(tl.int16, bitcast=True)
        result = xi16 < 0
    elif tl.constexpr(x.dtype.is_fp64()):
        xi64 = x.to(tl.int64, bitcast=True)
        result = xi64 < 0
    else:
        result = x < 0

    tl.store(y_ptr + offsets, result, mask=mask)


def signbit(x):
    x_contig = x.contiguous()
    out = torch.empty_like(x_contig, dtype=torch.bool)
    n_elements = out.numel()
    BLOCK_SIZE = 1024

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    signbit_kernel[grid](x_contig, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def bench_signbit(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"signbit(shape={shape})",
        {
            "torch": lambda: torch.signbit(x),
            "triton-riscv": lambda: signbit(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1310720000,), (1280000, 1280), (1250, 1024, 1537)]:
        bench_signbit(shape)
