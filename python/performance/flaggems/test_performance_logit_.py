import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def logit_kernel(
    x_ptr,
    n_elements,
    eps,
    has_eps: tl.constexpr,
    COMPUTE_FP32: tl.constexpr,
    COMPUTE_FP64: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    if COMPUTE_FP32:
        xc = x.to(tl.float32)
        if has_eps:
            xc = tl.maximum(xc, eps)
            xc = tl.minimum(xc, 1.0 - eps)
        y = tl.log(xc / (1.0 - xc))
        out = y.to(x.dtype)
    elif COMPUTE_FP64:
        xc = x
        if has_eps:
            xc = tl.maximum(xc, eps)
            xc = tl.minimum(xc, 1.0 - eps)
        out = tl.log(xc / (1.0 - xc))
    else:
        xc = x
        if has_eps:
            xc = tl.maximum(xc, eps)
            xc = tl.minimum(xc, 1.0 - eps)
        out = tl.log(xc / (1.0 - xc))

    tl.store(x_ptr + offsets, out, mask=mask)


def logit_(*args, **kwargs):
    if len(args) == 0:
        raise TypeError("logit_ expected at least 1 argument (got 0)")
    x = args[0]
    eps = None
    if len(args) > 1:
        eps = args[1]
    if "eps" in kwargs:
        eps = kwargs["eps"]

    if not isinstance(x, torch.Tensor):
        raise TypeError("logit_ expects a torch.Tensor as the first argument")
    if not x.is_floating_point():
        raise TypeError("logit_ expects a floating point tensor")

    has_eps = eps is not None
    eps_value = float(eps) if has_eps else 0.0

    needs_copy_back = not x.is_contiguous()
    buf = x if not needs_copy_back else x.contiguous()

    n_elements = buf.numel()
    if n_elements == 0:
        return x

    dtype = buf.dtype
    compute_in_fp32 = dtype in (torch.float16, torch.bfloat16)
    compute_in_fp64 = dtype == torch.float64

    BLOCK_SIZE = 1024

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    logit_kernel[grid](
        buf,
        n_elements,
        eps_value,
        has_eps=has_eps,
        COMPUTE_FP32=compute_in_fp32,
        COMPUTE_FP64=compute_in_fp64,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    if needs_copy_back:
        x.copy_(buf)

    return x


def bench_logit_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.125, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"logit_(shape={shape})",
        {
            "torch": lambda: x_torch.logit_(),
            "triton-riscv": lambda: logit_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1310720000,), (1280000, 1280), (1250, 1024, 1537)]:
        bench_logit_(shape)
