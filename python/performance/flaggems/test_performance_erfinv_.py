import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def erfinv_kernel_(
    x_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    y = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float64)
    y_abs = tl.abs(y)

    # |y| <= 0.7: central rational approximation.
    z = y * y
    num = ((-0.140543331 * z + 0.914624893) * z - 1.645349621) * z + 0.886226899
    dem = (
        ((0.012229801 * z - 0.329097515) * z + 1.442710462) * z - 2.118377725
    ) * z + 1.0
    x_central = y * num / dem

    # |y| > 0.7: tail approximation in sqrt(-log((1 - |y|) / 2)).
    z_t = tl.sqrt(-tl.log((1.0 - y_abs) / 2.0))
    num_t = ((1.641345311 * z_t + 3.429567803) * z_t - 1.624906493) * z_t - 1.970840454
    dem_t = (1.637067800 * z_t + 3.543889200) * z_t + 1.0
    x_tail = tl.where(y < 0, -num_t, num_t) / dem_t

    x = tl.where(y_abs <= 0.7, x_central, x_tail)

    # Two Newton steps: x -= (erf(x) - y) / ((2/sqrt(pi)) * exp(-x*x)).
    c = 2.0 / tl.sqrt(3.14159265358979323846)
    for _ in tl.static_range(2):
        f = libdevice.erf(x) - y
        fp = c * tl.exp(-x * x)
        x = x - f / fp

    # Boundary handling: NaN input flows through the tail branch as NaN.
    x = tl.where(y_abs == 1.0, tl.where(y < 0.0, float("-inf"), float("inf")), x)
    x = tl.where(y_abs > 1.0, float("nan"), x)

    tl.store(x_ptr + offsets, x.to(x_ptr.dtype.element_ty), mask=mask)


_TRITON_FLOAT_TYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _erfinv_contiguous(t):
    # t must be a contiguous tensor of a Triton-supported float dtype;
    # mutated in place by the kernel.
    n_elements = t.numel()
    if n_elements == 0:
        return t

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    erfinv_kernel_[grid](t, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return t


def erfinv_(x):
    if x.dtype not in _TRITON_FLOAT_TYPES:
        # fp64 (and any type torch knows but the kernel does not) keeps
        # aten's precision.
        return torch.ops.aten.erfinv_(x)

    if x.is_contiguous():
        _erfinv_contiguous(x)
        return x
    else:
        # Rewrite the caller's storage behind the strided view.
        y = _erfinv_contiguous(x.contiguous())
        x.copy_(y)
        return x


def bench_erfinv_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"erfinv_(shape={shape})",
        {
            "torch": lambda: x_torch.erfinv_(),
            "triton-riscv": lambda: erfinv_(x_triton),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1049624576,), (1025024, 1280), (1001, 1024, 1537)]:
        bench_erfinv_(shape)
