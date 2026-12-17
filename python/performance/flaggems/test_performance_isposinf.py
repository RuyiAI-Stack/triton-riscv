import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def isposinf_kernel(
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
    res = xf == float("inf")
    tl.store(out_ptr + offsets, res, mask=mask)


def isposinf(A):
    assert isinstance(A, torch.Tensor)
    A_c = A.contiguous()
    out = torch.empty_like(A_c, dtype=torch.bool)
    n_elements = A_c.numel()
    if n_elements == 0:
        return out
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    isposinf_kernel[grid](A_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def bench_isposinf(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x.view(-1)[::11] = float("inf")
    x.view(-1)[1::13] = -float("inf")
    x.view(-1)[2::17] = float("nan")
    benchmark.compare_providers(
        f"isposinf(shape={shape})",
        {
            "torch": lambda: torch.isposinf(x),
            "triton-riscv": lambda: isposinf(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(295698432,), (288768, 1280), (282, 1024, 1537)]:
        bench_isposinf(shape)
