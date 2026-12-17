from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import torch.nn.functional as F

import math

import torch
import triton
import triton.language as tl

# In-place alpha_dropout: input is mutated and returned.
# eval / p == 0 are no-ops on the input object; p == 1 writes signed zeros
# via mul_(0) (probed on torch CPU: the sign bit survives).

_ALPHA = 1.6732632423543772848170429916717
_SCALE = 1.0507009873554804934193349852946
_ALPHA_P = -_ALPHA * _SCALE


def _alpha_dropout_affine(p):
    if p == 0.0:
        return 1.0, 0.0
    keep = 1.0 - p
    a = 1.0 / math.sqrt(keep * (1.0 + p * _ALPHA_P * _ALPHA_P))
    b = -a * p * _ALPHA_P
    return a, b


@triton.jit
def _alpha_dropout_inplace_kernel(
    x_ptr, keep_ptr, out_ptr, n_elements, a, b, dropped, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    keep = tl.load(keep_ptr + offsets, mask=mask, other=0)
    res = tl.where(keep != 0, a * x + b, dropped)
    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def alpha_dropout_(input, p=0.5, train=True):
    """In-place alpha_dropout; eval and p == 0 return the input unchanged."""
    if not train or p == 0.0:
        return input
    if p == 1.0:
        return input.mul_(0.0)
    a, b = _alpha_dropout_affine(p)
    dropped = a * _ALPHA_P + b
    assert input.is_contiguous(), "alpha_dropout_ requires a contiguous tensor"
    keep = (torch.rand(input.shape, dtype=torch.float32, device=input.device) >= p).to(
        torch.uint8
    )
    n = input.numel()
    if n:
        _alpha_dropout_inplace_kernel[(triton.cdiv(n, 1024),)](
            input, keep, input, n, float(a), float(b), float(dropped), BLOCK=1024
        )
    return input


def check_dropout(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    sample = actual.flatten()
    alpha = -1.7580993408473766
    a = (0.6 * (1 + 0.4 * alpha**2)) ** -0.5
    b = -a * 0.4 * alpha
    dropped = torch.isclose(sample, sample.new_tensor(a * alpha + b))
    kept = torch.isclose(sample, sample.new_tensor(a + b))
    assert (dropped | kept).all() and abs(dropped.float().mean().item() - 0.4) < max(
        0.012, 6 / sample.numel() ** 0.5
    )


def bench_alpha_dropout_(rows):
    torch.manual_seed(99)
    a = torch.ones((rows, 128))
    b = torch.ones_like(a)
    return benchmark.compare_providers(
        f"alpha_dropout_(rows={rows})",
        {
            "torch": lambda: F.alpha_dropout(b, 0.4, training=True, inplace=True),
            "triton-riscv": lambda: alpha_dropout_(a, 0.4, train=True),
        },
        prepare={"torch": lambda: b.fill_(1), "triton-riscv": lambda: a.fill_(1)},
        check=check_dropout,
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [119022, 152348, 194005]:
        bench_alpha_dropout_(rows)
