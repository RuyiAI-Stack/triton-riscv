import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def isneginf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    res = xf == float("-inf")
    tl.store(out_ptr + offsets, res, mask=mask)


def isneginf(A):
    assert isinstance(A, torch.Tensor)
    n_elements = A.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    out = torch.empty_like(A, dtype=torch.bool)
    A_c = A.contiguous()
    isneginf_kernel[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def bench_isneginf(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x.view(-1)[::11] = float("inf")
    x.view(-1)[1::13] = -float("inf")
    x.view(-1)[2::17] = float("nan")
    benchmark.compare_providers(
        f"isneginf(shape={shape})",
        {
            "torch": lambda: torch.isneginf(x),
            "triton-riscv": lambda: isneginf(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(955252736,), (932864, 1280), (911, 1024, 1537)]:
        bench_isneginf(shape)
