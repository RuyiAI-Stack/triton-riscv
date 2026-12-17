import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def dgeglu_kernel(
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

    tanh_arg = 0.79788456 * a * (1.0 + 0.044715 * a * a)
    exp2x = tl.exp(2.0 * tanh_arg)
    tanh_out = (exp2x - 1.0) / (exp2x + 1.0)
    gelu_a = 0.5 * a * (1.0 + tanh_out)

    # dgelu/dx
    sech2 = 1.0 - tanh_out * tanh_out
    dgelu = 0.5 * (1.0 + tanh_out) + 0.5 * a * sech2 * 0.79788456 * (
        1.0 + 3.0 * 0.044715 * a * a
    )

    grad_a = grad_out * b * dgelu
    grad_b = grad_out * gelu_a

    tl.store(da_ptr + offsets, grad_a, mask=mask)
    tl.store(db_ptr + offsets, grad_b, mask=mask)


def dgeglu(grad_output: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
    if input_tensor.shape[-1] % 2 != 0:
        raise ValueError(
            "The last dimension of the input tensor must be even, but got "
            f"{input_tensor.shape[-1]}."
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
    dgeglu_kernel[grid](
        grad_output_c, a_c, b_c, da, db, n_elements, BLOCK_SIZE=BLOCK_SIZE
    )
    return torch.cat([da, db], dim=-1)


def torch_geglu(x):
    n = x.shape[-1] // 2
    a = x[..., :n]
    b = x[..., n:]
    return torch.nn.functional.gelu(a, approximate="tanh") * b


def bench_dgeglu(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    leaf = x.detach().requires_grad_()
    output = torch_geglu(leaf)
    grad = torch.rand_like(output)
    benchmark.compare_providers(
        f"dgeglu(shape={shape})",
        {
            "torch": lambda: torch.autograd.grad(output, leaf, grad, retain_graph=True)[
                0
            ],
            "triton-riscv": lambda: dgeglu(grad, x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(91226112,), (89088, 1280), (87, 1024, 1536)]:
        bench_dgeglu(shape)
