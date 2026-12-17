from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import torch.nn.functional as F

import torch
import triton
import triton.language as tl


@triton.jit
def _alias_copy_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    vals = tl.load(src_ptr + offsets, mask=mask)
    tl.store(dst_ptr + offsets, vals, mask=mask)


def alias_copy(x: torch.Tensor):
    out = torch.empty_like(x)
    n_elements = out.numel()
    if n_elements == 0:
        return out
    # Ensure contiguous memory for efficient linear copy
    src = x.contiguous() if not x.is_contiguous() else x
    if not out.is_contiguous():
        out = out.contiguous()
    if src.dtype != out.dtype:
        raise RuntimeError("alias_copy: dtype mismatch between input and output.")
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _alias_copy_kernel[grid](src, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def alias_copy_out(x: torch.Tensor, out: torch.Tensor):
    if x.dtype != out.dtype:
        raise RuntimeError("alias_copy_out: dtype of input and output must match.")
    if x.numel() != out.numel():
        raise RuntimeError(
            "alias_copy_out: input and output must have the same number of elements."
        )
    if x.device != out.device:
        raise RuntimeError(
            "alias_copy_out: input and output must be on the same device."
        )
    if not out.is_contiguous():
        raise RuntimeError("alias_copy_out: output tensor must be contiguous.")

    src = x.contiguous() if not x.is_contiguous() else x
    n_elements = out.numel()
    if n_elements == 0:
        return out

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _alias_copy_kernel[grid](src, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


import torch

def bench_alias_copy(size):
    torch.manual_seed(99)
    x = torch.randn(size, device='cpu', dtype=torch.float32)
    return benchmark.compare_providers(
        f"alias_copy(size={size})",
        {
            "torch": lambda: torch.ops.aten.alias_copy(x),
            "triton-riscv": lambda: alias_copy(x),
        },
        rtol=0.0001, atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [566358046, 736265459, 934490775]:
        bench_alias_copy(size)
