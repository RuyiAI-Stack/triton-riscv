import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def special_logit_kernel(x_ptr, out_ptr, n_elements, lo, hi, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)

    x = tl.where(x < lo, lo, x)
    x = tl.where(x > hi, hi, x)
    res = tl.log(x / (1.0 - x))

    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def _run(A, eps=None, out=None):
    A_c = A.contiguous()
    if out is None:
        out = torch.empty_like(A_c)
        out_c = out
    else:
        out_c = out if out.is_contiguous() else out.contiguous()
    n_elements = A_c.numel()
    if n_elements == 0:
        if out_c.data_ptr() != out.data_ptr():
            out.copy_(out_c)
        return out
    if eps is None:
        lo, hi = float("-inf"), float("inf")
    else:
        lo, hi = eps, 1.0 - eps
    grid = (triton.cdiv(n_elements, 1024),)
    special_logit_kernel[grid](A_c, out_c, n_elements, lo, hi, BLOCK_SIZE=1024)
    if out_c.data_ptr() != out.data_ptr():
        out.copy_(out_c)
    return out


def special_logit(input, eps=None, out=None):
    return _run(input, eps=eps, out=out)


def bench_special_logit(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.125, 0.875)
    benchmark.compare_providers(
        f"special_logit(shape={shape})",
        {
            "torch": lambda: torch.special.logit(x),
            "triton-riscv": lambda: special_logit(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(428867584,), (418816, 1280), (409, 1024, 1536)]:
        bench_special_logit(shape)
