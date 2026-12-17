from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def conj_physical_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    base = offsets * 2
    real = tl.load(in_ptr + base, mask=mask)
    imag = tl.load(in_ptr + base + 1, mask=mask)

    tl.store(out_ptr + base, real, mask=mask)
    tl.store(out_ptr + base + 1, -imag, mask=mask)


def conj_physical(input):
    if not input.is_complex():
        return input

    n_elements = input.numel()
    src = input if input.is_contiguous() else input.contiguous()
    output = torch.empty_like(src)
    in_real_ptr = torch.view_as_real(src)
    out_real_ptr = torch.view_as_real(output)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    conj_physical_kernel[grid](
        in_real_ptr,
        out_real_ptr,
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return output


def bench_conj_physical(shape):
    x = torch.randn(shape, dtype=torch.complex64, device="cpu")
    return benchmark.compare_providers(
        f"conj_physical(shape={shape})",
        {
            "torch": lambda: torch.conj_physical(x),
            "triton-riscv": lambda: conj_physical(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(62052609, 4), (79427339, 4), (101145752, 4)]:
        bench_conj_physical(shape)
