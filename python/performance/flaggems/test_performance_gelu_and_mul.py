# Ported from FlagOpen/FlagGems 199f594eb9, src/flag_gems/fused/gelu_and_mul.py.
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def gelu_none_and_mul_kernel(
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

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    x_fp32 = x.to(tl.float32)
    RCP_SQRT_2: tl.constexpr = 0.7071067811
    x_gelu = 0.5 * x_fp32 * (1 + tl.erf(x_fp32 * RCP_SQRT_2))
    out = x_gelu * y
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def gelu_none_and_mul_grad_kernel(
    x_ptr,
    y_ptr,
    dgrad_ptr,
    dx_ptr,
    dy_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    dgrad = tl.load(dgrad_ptr + offsets, mask=mask, other=0.0)

    RCP_SQRT_2: tl.constexpr = 0.7071067811
    COEFF: tl.constexpr = 0.7978845608028654

    x_fp32 = x.to(tl.float32)
    x_gelu = 0.5 * x_fp32 * (1 + tl.erf(x_fp32 * RCP_SQRT_2))

    d_gelu = dgrad * y
    dx = (
        d_gelu
        * 0.5
        * (
            1.0
            + tl.erf(x_fp32 * RCP_SQRT_2)
            + x_fp32 * COEFF * tl.exp(-0.5 * x_fp32 * x_fp32)
        )
    )

    dy = dgrad * x_gelu

    tl.store(dx_ptr + offsets, dx, mask=mask)
    tl.store(dy_ptr + offsets, dy, mask=mask)


@triton.jit
def gelu_tanh_and_mul_kernel(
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

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    x_fp32 = x.to(tl.float32)
    tanh_arg = x_fp32 * 0.79788456 * (1 + 0.044715 * x_fp32 * x_fp32)
    exp2x = tl.exp(2.0 * tanh_arg)
    tanh_val = (exp2x - 1.0) / (exp2x + 1.0)
    x_gelu = 0.5 * x_fp32 * (1 + tanh_val)
    out = x_gelu * y
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def gelu_tanh_and_mul_grad_kernel(
    x_ptr,
    y_ptr,
    dgrad_ptr,
    dx_ptr,
    dy_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    dgrad = tl.load(dgrad_ptr + offsets, mask=mask, other=0.0)

    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)

    sqrt_2_over_pi = 0.7978845608028654  # sqrt(2 / pi)
    a_cubed = x_fp32 * x_fp32 * x_fp32
    tanh_arg = sqrt_2_over_pi * (x_fp32 + 0.044715 * a_cubed)
    exp2x = tl.exp(2.0 * tanh_arg)
    tanh_result = (exp2x - 1.0) / (exp2x + 1.0)
    geglu_a = 0.5 * x_fp32 * (1 + tanh_result)
    dy = geglu_a * dgrad

    term1 = 0.5 * (1 + tanh_result)
    tanh_sq = tanh_result * tanh_result
    term2 = (
        0.5
        * x_fp32
        * (1 - tanh_sq)
        * (sqrt_2_over_pi * (1 + 3 * 0.044715 * x_fp32 * x_fp32))
    )
    dx = dgrad * y_fp32 * (term1 + term2)

    tl.store(dx_ptr + offsets, dx, mask=mask)
    tl.store(dy_ptr + offsets, dy, mask=mask)


def gelu_none_and_mul(x, y):
    x_c = x.contiguous()
    y_c = y.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return out
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    gelu_none_and_mul_kernel[grid](x_c, y_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(x)


def gelu_none_and_mul_grad(x, y, dgrad):
    x_c = x.contiguous()
    y_c = y.contiguous()
    dgrad_c = dgrad.contiguous()
    dx = torch.empty_like(x_c)
    dy = torch.empty_like(y_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return dx, dy
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    gelu_none_and_mul_grad_kernel[grid](
        x_c, y_c, dgrad_c, dx, dy, n_elements, BLOCK_SIZE=BLOCK_SIZE
    )
    return dx.view_as(x), dy.view_as(y)


def gelu_tanh_and_mul(x, y):
    x_c = x.contiguous()
    y_c = y.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return out
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    gelu_tanh_and_mul_kernel[grid](x_c, y_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out.view_as(x)


def gelu_tanh_and_mul_grad(x, y, dgrad):
    x_c = x.contiguous()
    y_c = y.contiguous()
    dgrad_c = dgrad.contiguous()
    dx = torch.empty_like(x_c)
    dy = torch.empty_like(y_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return dx, dy
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    gelu_tanh_and_mul_grad_kernel[grid](
        x_c, y_c, dgrad_c, dx, dy, n_elements, BLOCK_SIZE=BLOCK_SIZE
    )
    return dx.view_as(x), dy.view_as(y)


class GeluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, approximate="none"):
        ctx.save_for_backward(x, y)
        ctx.approximate = approximate
        if approximate == "none":
            return gelu_none_and_mul(x, y)
        elif approximate == "tanh":
            return gelu_tanh_and_mul(x, y)
        else:
            raise ValueError(f"Invalid approximate value: {approximate}")

    @staticmethod
    def backward(ctx, dgrad):
        x, y = ctx.saved_tensors
        if ctx.approximate == "none":
            dx, dy = gelu_none_and_mul_grad(x, y, dgrad)
        else:
            dx, dy = gelu_tanh_and_mul_grad(x, y, dgrad)
        return dx, dy, None


def gelu_and_mul(x, y, approximate="none"):
    return GeluAndMul.apply(x, y, approximate)


def bench_gelu_and_mul(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"gelu_and_mul(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.gelu(x, approximate="none") * y,
            "triton-riscv": lambda: gelu_and_mul(x, y, "none"),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(181403648,), (177152, 1280), (173, 1024, 1536)]:
        bench_gelu_and_mul(shape)
