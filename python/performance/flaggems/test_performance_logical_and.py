import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def logical_and_kernel(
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
    res = x.to(tl.int1).logical_and(y.to(tl.int1))
    tl.store(out_ptr + offsets, res, mask=mask)


def logical_and(A, B):
    A, B = torch.broadcast_tensors(A, B)
    A_c = A.contiguous()
    B_c = B.contiguous()
    out = torch.empty_like(A_c, dtype=torch.bool)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    logical_and_kernel[grid](A_c, B_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(A)


def bench_logical_and(shape):
    x = torch.randint(0, 2, shape, device="cpu", dtype=torch.int32)
    y = torch.randint(0, 2, shape, device="cpu", dtype=torch.int32)
    benchmark.compare_providers(
        f"logical_and(shape={shape})",
        {
            "torch": lambda: torch.logical_and(x, y),
            "triton-riscv": lambda: logical_and(x, y),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(673185792,), (657408, 1280), (642, 1024, 1537)]:
        bench_logical_and(shape)
