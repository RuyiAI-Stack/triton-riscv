import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def xor_kernel_tt(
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
    tl.store(out_ptr + offsets, x ^ y, mask=mask)


@triton.jit
def xor_kernel_ts(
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
    tl.store(out_ptr + offsets, x ^ y_val, mask=mask)


def _xor_impl(A, B, out=None):
    BLOCK_SIZE = 1024
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        A, B = torch.broadcast_tensors(A, B)
        A_c = A.contiguous()
        B_c = B.contiguous()
        if out is None:
            out = torch.empty_like(A_c)
        out_c = out if out.is_contiguous() else out.contiguous()
        n_elements = A_c.numel()
        if out.numel() != n_elements:
            raise ValueError(
                "Output tensor must have the same number of elements "
                "as the broadcast input"
            )
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        xor_kernel_tt[grid](A_c, B_c, out_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        if out_c.data_ptr() != out.data_ptr():
            out.copy_(out_c)
        return out
    elif isinstance(A, torch.Tensor):
        A_c = A.contiguous()
        if out is None:
            out = torch.empty_like(A_c)
        out_c = out if out.is_contiguous() else out.contiguous()
        n_elements = A_c.numel()
        if out.numel() != n_elements:
            raise ValueError(
                "Output tensor must have the same number of elements "
                "as the broadcast input"
            )
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        xor_kernel_ts[grid](A_c, B, out_c, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        if out_c.data_ptr() != out.data_ptr():
            out.copy_(out_c)
        return out
    else:
        # scalar ^ tensor: swap the operands so the tensor runs first
        # through the scalar kernel (upstream xor_scalar_tensor).
        return _xor_impl(B, A, out=out)


def xor(A, B):
    if isinstance(B, torch.Tensor) and A.dtype != B.dtype:
        # torch promotes mixed operand dtypes before computing.
        dt = torch.promote_types(A.dtype, B.dtype)
        A = A.to(dt)
        B = B.to(dt)
    return _xor_impl(A, B)


def bench___xor__(shape):
    x = torch.randint(-128, 128, shape, device="cpu", dtype=torch.int32)
    y = torch.randint(-128, 128, shape, device="cpu", dtype=torch.int32)
    benchmark.compare_providers(
        f"__xor__(shape={shape})",
        {
            "torch": lambda: torch.bitwise_xor(x, y),
            "triton-riscv": lambda: xor(x, y),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(438304768,), (428032, 1280), (418, 1024, 1537)]:
        bench___xor__(shape)
