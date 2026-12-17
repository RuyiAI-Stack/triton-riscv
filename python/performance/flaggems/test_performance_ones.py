from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def ones_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(output_ptr + offsets, 1.0, mask=mask)


def ones(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device("cpu")

    out = torch.empty(size, device=device, dtype=dtype)
    N = out.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    ones_kernel[grid](out, N, BLOCK_SIZE)
    return out


def bench_ones(rows):
    torch.manual_seed(99)

    return benchmark.compare_providers(
        f"ones(rows={rows})",
        {
            "torch": lambda: torch.ones((rows, 256), dtype=torch.float32, device="cpu"),
            "triton-riscv": lambda: ones(
                (rows, 256), dtype=torch.float32, device="cpu"
            ),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [1750825, 2241056, 2853844]:
        bench_ones(rows)
