import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def addcdiv_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    n_elements,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    t1 = tl.load(t1_ptr + offsets, mask=mask)
    t2 = tl.load(t2_ptr + offsets, mask=mask)

    res = x + value * (t1 / t2)
    tl.store(out_ptr + offsets, res, mask=mask)


def addcdiv(inp, tensor1, tensor2, *, value=1.0):
    b_inp, b_t1, b_t2 = torch.broadcast_tensors(inp, tensor1, tensor2)
    c_inp = b_inp.contiguous()
    c_t1 = b_t1.contiguous()
    c_t2 = b_t2.contiguous()

    out = torch.empty_like(c_inp)

    n_elements = c_inp.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    addcdiv_kernel[grid](
        c_inp, c_t1, c_t2, out, n_elements, value, BLOCK_SIZE=BLOCK_SIZE
    )
    return out.view_as(inp)


def bench_addcdiv(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    divisor = torch.empty_like(x).uniform_(0.25, 1.25)
    benchmark.compare_providers(
        f"addcdiv(shape={shape})",
        {
            "torch": lambda: torch.addcdiv(x, y, divisor, value=2.5),
            "triton-riscv": lambda: addcdiv(x, y, divisor, value=2.5),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(444596224,), (434176, 1280), (424, 1024, 1536)]:
        bench_addcdiv(shape)
