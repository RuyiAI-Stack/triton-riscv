import torch
import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    sigmoid_a = 1.0 / (1.0 + tl.exp(-a))
    silu_a = a * sigmoid_a
    out = silu_a * b

    tl.store(out_ptr + offsets, out, mask=mask)


def swiglu(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2 != 0:
        raise ValueError(
            f"The last dimension of must be even number, got {x.shape[-1]}"
        )
    a, b = torch.chunk(x, 2, dim=-1)
    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty_like(a_c)
    n_elements = a_c.numel()
    if n_elements == 0:
        return out

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    swiglu_kernel[grid](a_c, b_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out
