from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def blackman_window_kernel(
    out_ptr,
    formula_len,
    window_length,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < window_length
    n = offsets.to(tl.float32)
    m1 = (formula_len - 1).to(tl.float32)
    two_pi_n = 6.283185307179586 * n / m1
    val = 0.42 - 0.5 * tl.cos(two_pi_n) + 0.08 * tl.cos(2.0 * two_pi_n)
    tl.store(out_ptr + offsets, val.to(out_ptr.dtype.element_ty), mask=mask)


def blackman_window(
    window_length,
    periodic=True,
    *,
    dtype=None,
    layout=None,
    device=None,
    requires_grad=False,
):
    if dtype is not None and not dtype.is_floating_point:
        # torch: "...window expects floating point dtypes"
        raise RuntimeError(
            f"{__name__.rsplit('.', 1)[-1]} expects floating point dtypes, got: {dtype}"
        )
    if layout not in (None, torch.strided):
        raise NotImplementedError("only torch.strided layout is supported")
    if device is not None and str(device) not in ("cpu", "torch:cpu"):
        raise NotImplementedError("only the CPU device is supported")
    if requires_grad:
        raise NotImplementedError("the example kernels do not participate in autograd")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if dtype == torch.float64:
        return torch.blackman_window(window_length, periodic=periodic, dtype=dtype)

    out = torch.empty((window_length,), dtype=dtype)
    if window_length == 0:
        return out
    if window_length == 1:
        # torch special-cases length-1 windows to [1.0]; the formulas are
        # undefined or wrong at a single point.
        out.fill_(1.0)
        return out
    formula_len = window_length + 1 if periodic else window_length

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(window_length, BLOCK_SIZE),)
    blackman_window_kernel[grid](out, formula_len, window_length, BLOCK_SIZE=BLOCK_SIZE)
    return out


def bench_blackman_window(size):
    periodic = True
    return benchmark.compare_providers(
        f"blackman_window(size={size})",
        {
            "torch": lambda: torch.blackman_window(size, periodic=periodic),
            "triton-riscv": lambda: blackman_window(size, periodic=periodic),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [68528332, 87716264, 111701181]:
        bench_blackman_window(size)
