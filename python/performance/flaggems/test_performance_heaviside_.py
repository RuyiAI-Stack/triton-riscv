import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def heaviside_kernel__tt(
    x_ptr,
    values_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    values = tl.load(values_ptr + offsets, mask=mask, other=0.0)

    y = tl.where(x > 0, 1.0, tl.where(x < 0, 0.0, tl.where(x == 0, values, 0.0))).to(
        out_ptr.dtype.element_ty
    )

    tl.store(out_ptr + offsets, y, mask=mask)


@triton.jit
def heaviside_kernel__ts(
    x_ptr,
    values,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    y = tl.where(x > 0, 1.0, tl.where(x < 0, 0.0, tl.where(x == 0, values, 0.0))).to(
        out_ptr.dtype.element_ty
    )

    tl.store(out_ptr + offsets, y, mask=mask)


def heaviside_(x: torch.Tensor, values):
    if isinstance(values, torch.Tensor) and values.dtype != x.dtype:
        raise RuntimeError(
            "heaviside is not yet implemented for tensors with different datatypes"
        )
    if x.dtype == torch.bfloat16 or (
        isinstance(values, torch.Tensor) and values.dtype == torch.bfloat16
    ):
        # bf16 promotes through the broken fp32->bf16 trunc (issue #114); the torch op keeps
        # the in-place identity contract.
        if not isinstance(values, torch.Tensor):
            values = torch.tensor(values, dtype=x.dtype)
        return torch.heaviside(x, values, out=x)
    # Compute into a contiguous buffer of x's shape, then copy back so the
    # original (possibly non-contiguous) tensor is updated in place.
    if isinstance(values, torch.Tensor):
        values = torch.broadcast_to(values, x.shape)
        x_c = x.contiguous()
        values_c = values.contiguous()
        out = torch.empty_like(x_c)
        n_elements = x_c.numel()
        if n_elements == 0:
            return x
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        heaviside_kernel__tt[grid](
            x_c, values_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE
        )
    else:
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n_elements = x_c.numel()
        if n_elements == 0:
            return x
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        heaviside_kernel__ts[grid](x_c, values, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    x.copy_(out)
    return x


def bench_heaviside_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x.view(-1)[::7] = 0
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"heaviside_(shape={shape})",
        {
            "torch": lambda: x_torch.heaviside_(y),
            "triton-riscv": lambda: heaviside_(x_triton, y),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(227540992,), (222208, 1280), (217, 1024, 1537)]:
        bench_heaviside_(shape)
