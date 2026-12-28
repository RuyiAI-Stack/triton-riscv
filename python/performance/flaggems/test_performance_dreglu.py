import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def dreglu_kernel(
    grad_out_ptr,
    a_ptr,
    b_ptr,
    da_ptr,
    db_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0)
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0)

    relu_a = tl.maximum(a, 0.0)
    d_relu_a = tl.where(a > 0, 1.0, 0.0)
    grad_a = grad_out * d_relu_a * b
    grad_b = grad_out * relu_a

    tl.store(da_ptr + offsets, grad_a, mask=mask)
    tl.store(db_ptr + offsets, grad_b, mask=mask)


def dreglu(grad_output: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
    shape = input_tensor.shape
    if shape[:-1] != grad_output.shape[:-1] or shape[-1] != 2 * grad_output.shape[-1]:
        raise ValueError(
            f"Shape mismatch: input {shape} vs grad_output {grad_output.shape}"
        )
    a, b = torch.chunk(input_tensor, 2, dim=-1)
    grad_output_c = grad_output.contiguous()
    a_c = a.contiguous()
    b_c = b.contiguous()
    da = torch.empty_like(a_c)
    db = torch.empty_like(b_c)
    n_elements = a_c.numel()
    if n_elements == 0:
        return torch.cat([da, db], dim=-1)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    dreglu_kernel[grid](
        grad_output_c, a_c, b_c, da, db, n_elements, BLOCK_SIZE=BLOCK_SIZE
    )
    return torch.cat([da, db], dim=-1)


def torch_reglu(x):
    n = x.shape[-1] // 2
    a = x[..., :n]
    b = x[..., n:]
    return torch.clamp(a, min=0.0) * b


def bench_dreglu(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    # clamp and ReLU have different PyTorch subgradients at exactly zero.
    # Sample the differentiable region for this backward comparison.
    x.masked_fill_(x == 0, 0.125)
    leaf = x.detach().requires_grad_()
    output = torch_reglu(leaf)
    grad = torch.rand_like(output)
    benchmark.compare_providers(
        f"dreglu(shape={shape})",
        {
            "torch": lambda: torch.autograd.grad(output, leaf, grad, retain_graph=True)[
                0
            ],
            "triton-riscv": lambda: dreglu(grad, x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(78643200,), (76800, 1280), (75, 1024, 1536)]:
        bench_dreglu(shape)
