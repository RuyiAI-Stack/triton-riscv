import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def arcsinh_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    # Compute asinh using: asinh(x) = log(x + sqrt(x*x + 1))
    x_f32 = x.to(tl.float32)
    tmp = x_f32 * x_f32 + 1.0
    sqrt_term = tl.sqrt(tmp)
    y_f32 = tl.log(x_f32 + sqrt_term)

    # Store result; will cast to out dtype as needed
    tl.store(out_ptr + offsets, y_f32, mask=mask)


def _arcsinh_impl(input_tensor: torch.Tensor, out_tensor: torch.Tensor = None):
    if input_tensor.is_floating_point():
        result_dtype = input_tensor.dtype
    else:
        result_dtype = torch.float32

    x = input_tensor
    n_elements = x.numel()

    if out_tensor is None:
        out = torch.empty_like(x, dtype=result_dtype, device=x.device)
    else:
        if out_tensor.numel() != n_elements:
            raise ValueError(
                "Output tensor must have the same number of elements as input"
            )
        if out_tensor.dtype != result_dtype:
            raise TypeError(
                f"Output tensor has dtype {out_tensor.dtype}, expected {result_dtype}"
            )
        out = out_tensor

    x_contig = x.contiguous()
    out_contig = out if out.is_contiguous() else out.contiguous()

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    arcsinh_kernel[grid](x_contig, out_contig, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if out_contig.data_ptr() != out.data_ptr():
        out.copy_(out_contig)

    return out


def arcsinh(input_tensor: torch.Tensor):
    return _arcsinh_impl(input_tensor)


def bench_arcsinh(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"arcsinh(shape={shape})",
        {
            "torch": lambda: torch.arcsinh(x),
            "triton-riscv": lambda: arcsinh(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(54525952,), (53248, 1280), (52, 1024, 1537)]:
        bench_arcsinh(shape)
