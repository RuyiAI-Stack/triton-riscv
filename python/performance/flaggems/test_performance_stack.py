"""CPU benchmark extracted from python/examples/flaggems/stack.py."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def stack_copy_func_kernel(
    out_ptr,
    in_ptr,
    dim_size_out,
    dim_prod_post,
    dim_offset,
    total_elements,
    BLOCK_X: tl.constexpr,
):
    pid_x = tl.program_id(0)

    block_start = pid_x.to(tl.int64) * BLOCK_X
    offsets = tl.arange(0, BLOCK_X).to(tl.int64)
    idx = block_start + offsets
    scalar_zero = offsets * 0

    dim_size_out = dim_size_out + scalar_zero
    dim_prod_post = dim_prod_post + scalar_zero
    dim_offset = dim_offset + scalar_zero
    total_elements = total_elements + scalar_zero

    mask = idx < total_elements

    pre_idx = idx // dim_prod_post
    post_idx = idx % dim_prod_post

    out_idx = (
        pre_idx * dim_size_out * dim_prod_post + dim_offset * dim_prod_post + post_idx
    )

    data = tl.load(in_ptr + idx, mask=mask)
    tl.store(out_ptr + out_idx, data, mask=mask)


def stack(
    tensors: tuple[torch.Tensor, ...] | list[torch.Tensor], dim: int = 0
) -> torch.Tensor:
    if len(tensors) == 0:
        raise RuntimeError("stack expected a non-empty TensorList")

    inp_shapes = [list(_.shape) for _ in tensors]
    inp0_shape = inp_shapes[0]
    for i, s in enumerate(inp_shapes[1:]):
        ndim = tensors[i + 1].dim()
        if (dim < -ndim - 1) or (dim > ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                f"[{-ndim - 1}, {ndim}], but got {dim})"
            )
        if s != inp0_shape:
            raise RuntimeError(
                "stack expects each tensor to be equal size, but got "
                f"{inp0_shape} at entry 0 and {s} at entry {i + 1}"
            )

    if dim < 0:
        dim = dim + len(inp0_shape) + 1

    dtypes = [t.dtype for t in tensors]
    dtype = dtypes[0]
    for dt in dtypes[1:]:
        dtype = torch.promote_types(dtype, dt)
    tensors = [t.to(dtype) if t.dtype != dtype else t for t in tensors]
    device = tensors[0].device
    out_shape = [*inp0_shape[:dim], len(tensors), *inp0_shape[dim:]]
    out = torch.empty(out_shape, dtype=dtype, device=device)

    dim_prod_post = 1
    for s in inp0_shape[dim:]:
        dim_prod_post *= s

    BLOCK = 1024
    dim_size_out = len(tensors)
    for dim_offset, tensor in enumerate(tensors):
        tensor = tensor.contiguous()
        total_elements = tensor.numel()
        grid = (triton.cdiv(total_elements, BLOCK),)

        stack_copy_func_kernel[grid](
            out,
            tensor,
            dim_size_out,
            dim_prod_post,
            dim_offset,
            total_elements,
            BLOCK_X=BLOCK,
        )

    return out


def bench_stack(count, m, n, dim):
    xs = [torch.randn(n, m, dtype=torch.float32).T for _ in range(count)]
    benchmark.compare_providers(
        f"stack(count={count}, m={m}, n={n}, dim={dim})",
        {
            "torch": lambda: torch.stack(xs, dim=dim),
            "triton-riscv": lambda: stack(xs, dim=dim),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (2, 8192, 8192, 0),
        (3, 6144, 8192, 1),
        (4, 4096, 10240, 0),
    ]:
        bench_stack(*shape)
