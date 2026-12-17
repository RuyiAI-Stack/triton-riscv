import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def logical_or_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    res = x.to(tl.int1).logical_or(y.to(tl.int1))
    tl.store(out_ptr + offsets, res, mask=mask)


def logical_or(A, B):
    assert isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor)
    n_elements = A.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    out = torch.empty_like(A, dtype=torch.bool)
    A_c = A.contiguous()
    B_c = B.contiguous()
    logical_or_kernel[grid](A_c, B_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def bench_logical_or(shape):
    x = torch.randint(0, 2, shape, device="cpu", dtype=torch.int32)
    y = torch.randint(0, 2, shape, device="cpu", dtype=torch.int32)
    benchmark.compare_providers(
        f"logical_or(shape={shape})",
        {
            "torch": lambda: torch.logical_or(x, y),
            "triton-riscv": lambda: logical_or(x, y),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1251999744,), (1222656, 1280), (1194, 1024, 1537)]:
        bench_logical_or(shape)
