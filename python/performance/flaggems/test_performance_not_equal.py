import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def not_equal_kernel_tt(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    res = x.to(tl.float32) != y.to(tl.float32)
    tl.store(out_ptr + offsets, res, mask=mask)


@triton.jit
def not_equal_kernel_ts(
    x_ptr,
    y_val,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    res = x.to(tl.float32) != y_val
    tl.store(out_ptr + offsets, res, mask=mask)


def not_equal(A, B):
    if isinstance(B, torch.Tensor):
        if A.dtype != B.dtype:
            # torch promotes mixed operand dtypes before comparing.
            dt = torch.promote_types(A.dtype, B.dtype)
            A = A.to(dt)
            B = B.to(dt)
        A, B = torch.broadcast_tensors(A, B)
        A_c = A.contiguous()
        B_c = B.contiguous()
        out = torch.empty_like(A_c, dtype=torch.bool)
        n_elements = A_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        not_equal_kernel_tt[grid](A_c, B_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view_as(A)
    else:
        return not_equal_scalar(A, B)


def not_equal_scalar(A, B):
    A_c = A.contiguous()
    out = torch.empty_like(A_c, dtype=torch.bool)
    n_elements = A_c.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    not_equal_kernel_ts[grid](A_c, B, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(A)


def bench_not_equal(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y.view(-1)[::2].copy_(x.view(-1)[::2])
    benchmark.compare_providers(
        f"not_equal(shape={shape})",
        {
            "torch": lambda: torch.not_equal(x, y),
            "triton-riscv": lambda: not_equal(x, y),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1040187392,), (1015808, 1280), (992, 1024, 1537)]:
        bench_not_equal(shape)
