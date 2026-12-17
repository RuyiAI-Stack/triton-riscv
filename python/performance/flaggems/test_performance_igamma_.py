import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def igamma_kernel_(
    a_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    COMPUTE_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)

    a_f = a.to(COMPUTE_DTYPE)
    x_f = x.to(COMPUTE_DTYPE)

    pi = 3.1415926535897932384626433832795028841971

    # lgamma(a) via Lanczos, reflected below 0.5
    reflect_mask = a_f < 0.5
    a_refl = tl.where(reflect_mask, 1.0 - a_f, a_f)
    z = a_refl - 1.0
    p = (
        0.99999999999980993
        + 676.5203681218851 / (z + 1.0)
        + -1259.1392167224028 / (z + 2.0)
        + 771.32342877765313 / (z + 3.0)
        + -176.61502916214059 / (z + 4.0)
        + 12.507343278686905 / (z + 5.0)
        + -0.13857109526572012 / (z + 6.0)
        + 9.9843695780195716e-6 / (z + 7.0)
        + 1.5056327351493116e-7 / (z + 8.0)
    )
    t = z + 7.5
    log_gamma_a = 0.9189385332046727 + (z + 0.5) * tl.log(t) - t + tl.log(p)
    log_gamma_a = tl.where(
        reflect_mask,
        tl.log(pi / tl.abs(tl.sin(pi * a_f))) - log_gamma_a,
        log_gamma_a,
    )

    # common prefactor ax = x^a * e^{-x} / Gamma(a)
    ax = tl.exp(a_f * tl.log(x_f) - x_f - log_gamma_a)

    # power series (x < a + 1): P = ax * sum x^n / (a...(a+n))
    small_x = x_f < (a_f + 1.0)
    series_term = 1.0 / a_f
    series_result = series_term
    ap = a_f
    for _ in range(60):
        ap = ap + 1.0
        series_term = series_term * x_f / ap
        series_result = series_result + series_term
    series_res = ax * series_result

    # Lentz continued fraction for Q (x >= a + 1); P = 1 - Q
    fpmin = 1e-30
    b = x_f + 1.0 - a_f
    c = b * 0.0 + 1.0e30
    d = 1.0 / b
    h = d
    n = 1.0
    for _ in range(60):
        an = -n * (n - a_f)
        b = b + 2.0
        d = an * d + b
        d = tl.where(tl.abs(d) < fpmin, fpmin, d)
        c = b + an / c
        c = tl.where(tl.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        delta = c * d
        h = h * delta
        n = n + 1.0
    cf_res = 1.0 - ax * h

    result = tl.where(small_x, series_res, cf_res)
    result = tl.where(x_f == 0.0, 0.0, result)
    result = tl.minimum(result, 1.0)
    result = tl.maximum(result, 0.0)
    result = tl.where(x_f == float("inf"), 1.0, result)
    result = tl.where(x_f < 0.0, float("nan"), result)
    result = tl.where(a_f <= 0.0, float("nan"), result)
    result = tl.where(x_f != x_f, x_f, result)
    result = tl.where(a_f != a_f, a_f, result)

    tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


def igamma_(self, other):
    """In-place regularized lower incomplete gamma function P(a, x).

    Computes P(a, x) = gamma(a, x) / Gamma(a) where a=self and x=other.
    The result is stored in self (in-place operation).
    """
    if not isinstance(self, torch.Tensor):
        raise TypeError("igamma_ expects a torch.Tensor as the first argument")
    if not isinstance(other, torch.Tensor):
        raise TypeError("igamma_ expects a torch.Tensor as the second argument")

    # Handle empty tensors
    if self.numel() == 0:
        return self

    # Broadcast shapes
    output_shape = torch.broadcast_shapes(self.shape, other.shape)
    n_elements = 1
    for dim in output_shape:
        n_elements *= dim

    if n_elements == 0:
        return self

    # Broadcast and make contiguous
    a_tensor = self.expand(output_shape).contiguous()
    x_tensor = other.expand(output_shape).contiguous()

    # Allocate output tensor
    result = torch.empty_like(a_tensor)

    compute_dtype = tl.float64 if a_tensor.dtype == torch.float64 else tl.float32
    grid = (triton.cdiv(n_elements, 1024),)
    igamma_kernel_[grid](
        a_tensor,
        x_tensor,
        result,
        n_elements,
        COMPUTE_DTYPE=compute_dtype,
        BLOCK_SIZE=1024,
    )

    # Copy result back to self (in-place)
    self.copy_(result)
    return self


def bench_igamma_(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.125, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.125, 0.875)
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"igamma_(shape={shape})",
        {
            "torch": lambda: x_torch.igamma_(y),
            "triton-riscv": lambda: igamma_(x_triton, y),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(10485760,), (10240, 1280), (10, 1024, 1537)]:
        bench_igamma_(shape)
