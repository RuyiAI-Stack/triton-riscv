import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def relu6_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.maximum(x, 0)
    y = tl.minimum(y, 6)
    # PyTorch's clamp propagates NaN while tl.maximum/tl.minimum drop it.
    y = tl.where(x != x, x, y)
    tl.store(out_ptr + offsets, y, mask=mask)


def relu6(*args, **kwargs):
    x = (
        args[0]
        if len(args) > 0
        else kwargs.get("input", kwargs.get("self", kwargs.get("x")))
    )
    if x is None:
        raise TypeError(
            "relu6 expects a tensor as the first positional argument or keyword 'input'/'self'/'x'."
        )

    x_contig = x.contiguous()

    out = torch.empty_like(x_contig)
    n_elements = out.numel()
    BLOCK_SIZE = 1024

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    relu6_kernel[grid](x_contig, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


def bench_relu6(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-8.0, 8.0)
    benchmark.compare_providers(
        f"relu6(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.relu6(x),
            "triton-riscv": lambda: relu6(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(577765376,), (564224, 1280), (551, 1024, 1536)]:
        bench_relu6(shape)
