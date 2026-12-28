from pathlib import Path
import sys
import enum
import torch
import triton.language as tl
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


class MemOverlap(enum.Enum):
    No = 0
    Yes = 1
    TooHard = 2


def has_internal_overlapping(x: torch.Tensor):
    if x.is_contiguous():
        return MemOverlap.No
    if torch.ops.aten.is_non_overlapping_and_dense(x):
        return MemOverlap.No
    for size, stride in zip(x.size(), x.stride()):
        if size > 1 and stride == 0:
            return MemOverlap.Yes
    return MemOverlap.TooHard


@triton.jit
def select_scatter_kernel(
    out_ptr,
    inp_ptr,
    src_ptr,
    total_elements,
    dim_size,
    dim_prod_post,
    index,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = block_start + offsets < total_elements
    idx = block_start + offsets

    pre_idx = idx // (dim_size * dim_prod_post)
    dim_idx = (idx // dim_prod_post) % dim_size
    post_idx = idx % dim_prod_post

    select_mask = dim_idx == index

    inp_data = tl.load(inp_ptr + idx, mask=mask)

    src_idx = pre_idx * dim_prod_post + post_idx
    src_data = tl.load(src_ptr + src_idx, mask=mask & select_mask)
    result = tl.where(select_mask, src_data, inp_data)
    tl.store(out_ptr + idx, result, mask=mask)


def select_scatter(inp, src, dim, index):
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index >= -inp.size(dim) and index < inp.size(dim), "Invalid index"
    dim = dim % inp.ndim
    index = index % inp.size(dim)

    valid_shape = list(inp.shape)
    del valid_shape[dim]
    assert list(src.shape) == valid_shape, (
        "Expected src to have a size equal to the slice of self"
    )

    if has_internal_overlapping(inp) == MemOverlap.Yes:
        out = torch.empty(inp.size(), dtype=inp.dtype, device=inp.device)
    else:
        out = torch.empty_strided(
            inp.size(), inp.stride(), dtype=inp.dtype, device=inp.device
        )

    inp = inp.contiguous()
    src = src.contiguous()

    total_elements = inp.numel()
    dim_size = inp.size(dim)

    dim_prod_post = 1
    for d in range(dim + 1, inp.ndim):
        dim_prod_post *= inp.size(d)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

    select_scatter_kernel[grid](
        out,
        inp,
        src,
        total_elements,
        dim_size,
        dim_prod_post,
        index,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return out


def bench_select_scatter(size):
    torch.manual_seed(99)
    dim = 1
    if dim == 0:
        inp = torch.randn(size, 8, dtype=torch.float32, device="cpu")
        src = torch.randn(8, dtype=torch.float32, device="cpu")
        index = size // 2
    else:
        inp = torch.randn(8, size, dtype=torch.float32, device="cpu")
        src = torch.randn(8, dtype=torch.float32, device="cpu")
        index = size // 2
    inp_ref = inp.clone()
    return benchmark.compare_providers(
        f"select_scatter(size={size})",
        {
            "torch": lambda: torch.select_scatter(inp_ref, src, dim, index),
            "triton-riscv": lambda: select_scatter(inp, src, dim, index),
        },
        rtol=1e-05,
        atol=1e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [104857600, 134217728, 170917888]:
        bench_select_scatter(size)
