import torch
import triton
import triton.language as tl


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
