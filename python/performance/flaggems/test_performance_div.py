import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def true_div_kernel_tt(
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
    res = x / y
    tl.store(out_ptr + offsets, res, mask=mask)


@triton.jit
def true_div_kernel_ts(
    x_ptr,
    y_val,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    res = x / y_val
    tl.store(out_ptr + offsets, res, mask=mask)


@triton.jit
def true_div_kernel_st(
    x_val,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    y = tl.load(y_ptr + offsets, mask=mask)
    res = x_val / y
    tl.store(out_ptr + offsets, res, mask=mask)


def _invoke_kernel(kernel_tt, kernel_ts, kernel_st, A, B, out=None, kwargs=None):
    if kwargs is None:
        kwargs = {}
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        A, B = torch.broadcast_tensors(A, B)
        A_c = A.contiguous()
        B_c = B.contiguous()
        common_dtype = torch.promote_types(A.dtype, B.dtype)
        A_c = A_c.to(common_dtype)
        B_c = B_c.to(common_dtype)
        if out is None:
            # true_divide always returns float unless specified otherwise in some contexts, but
            # actually PyTorch promotes integer division to float.
            # We'll just let PyTorch decide the out type for true_divide if we want, or manually promote.
            if "true_div" in kernel_tt.__name__ and not common_dtype.is_floating_point:
                common_dtype = torch.get_default_dtype()
                A_c = A_c.to(common_dtype)
                B_c = B_c.to(common_dtype)
            out = torch.empty_like(A_c, dtype=common_dtype)
        n_elements = A_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        kernel_tt[grid](A_c, B_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE, **kwargs)
        return out.view_as(A)
    elif isinstance(A, torch.Tensor):
        A_c = A.contiguous()
        if "true_div" in kernel_ts.__name__ and not A_c.is_floating_point():
            A_c = A_c.to(torch.get_default_dtype())
        if out is None:
            out = torch.empty_like(A_c)
        n_elements = A_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        kernel_ts[grid](A_c, B, out, n_elements, BLOCK_SIZE=BLOCK_SIZE, **kwargs)
        return out.view_as(A)
    elif isinstance(B, torch.Tensor):
        B_c = B.contiguous()
        if "true_div" in kernel_st.__name__ and not B_c.is_floating_point():
            B_c = B_c.to(torch.get_default_dtype())
        if out is None:
            out = torch.empty_like(B_c)
        n_elements = B_c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        kernel_st[grid](A, B_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE, **kwargs)
        return out.view_as(B)
    else:
        return None


def true_divide(A, B):
    res = _invoke_kernel(
        true_div_kernel_tt, true_div_kernel_ts, true_div_kernel_st, A, B
    )
    if res is not None:
        return res
    return torch.tensor(A / B)


def bench_div(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.25, 1.25)
    benchmark.compare_providers(
        f"div(shape={shape})",
        {
            "torch": lambda: torch.div(x, y),
            "triton-riscv": lambda: true_divide(x, y),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(555745280,), (542720, 1280), (530, 1024, 1537)]:
        bench_div(shape)
