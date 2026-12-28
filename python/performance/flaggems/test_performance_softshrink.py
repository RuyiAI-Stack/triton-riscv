import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def softshrink_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    lambd,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    x32 = x.to(tl.float32)

    threshold = lambd  # scalar float32

    gt = x32 > threshold
    lt = x32 < -threshold
    res32 = tl.where(gt, x32 - threshold, tl.where(lt, x32 + threshold, 0.0))

    # Propagate NaN: if x is NaN, keep it
    res32 = tl.where(x32 != x32, x32, res32)

    res = res32.to(x.dtype)
    tl.store(out_ptr + offsets, res, mask=mask)


def _check_supported_dtype(t: torch.Tensor):
    if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(
            f"Unsupported dtype {t.dtype}. Supported dtypes are float16, bfloat16, and float32."
        )


def _launch_softshrink_kernel(x: torch.Tensor, out: torch.Tensor, lambd: float):
    n_elements = x.numel()
    if n_elements == 0:
        return
    BLOCK_SIZE = 1024

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    softshrink_kernel[grid](
        x,
        out,
        n_elements,
        float(lambd),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )


def softshrink(input: torch.Tensor, lambd: float = 0.5):
    _check_supported_dtype(input)
    x = input.contiguous()
    out = torch.empty_like(x)
    _launch_softshrink_kernel(x, out, lambd)
    return out.reshape_as(input)


def bench_softshrink(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"softshrink(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.softshrink(x),
            "triton-riscv": lambda: softshrink(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(556793856,), (543744, 1280), (531, 1024, 1537)]:
        bench_softshrink(shape)
