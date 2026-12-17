import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def dswiglu_kernel(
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

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    sig = 1.0 / (1.0 + tl.exp(-a))
    silu = a * sig
    d_silu = sig + a * sig * (1.0 - sig)

    grad_a = grad_out * b * d_silu
    grad_b = grad_out * silu

    tl.store(da_ptr + offsets, grad_a, mask=mask)
    tl.store(db_ptr + offsets, grad_b, mask=mask)


def dswiglu(grad_output: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
    shape = input_tensor.shape
    assert shape[-1] % 2 == 0, (
        f"The last dimension of input_tensor must be an even number, got {shape[-1]}"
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
    dswiglu_kernel[grid](
        grad_output_c, a_c, b_c, da, db, n_elements, BLOCK_SIZE=BLOCK_SIZE
    )
    return torch.cat([da, db], dim=-1)


def torch_swiglu(x):
    n = x.shape[-1] // 2
    a = x[..., :n]
    b = x[..., n:]
    return torch.nn.functional.silu(a) * b


def bench_dswiglu(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    leaf = x.detach().requires_grad_()
    output = torch_swiglu(leaf)
    grad = torch.rand_like(output)
    benchmark.compare_providers(
        f"dswiglu(shape={shape})",
        {
            "torch": lambda: torch.autograd.grad(output, leaf, grad, retain_graph=True)[
                0
            ],
            "triton-riscv": lambda: dswiglu(grad, x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(90177536,), (88064, 1280), (86, 1024, 1536)]:
        bench_dswiglu(shape)
