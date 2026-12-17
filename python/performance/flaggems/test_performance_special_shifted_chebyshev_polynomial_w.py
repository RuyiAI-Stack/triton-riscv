from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl

# Shifted Chebyshev W*_n (fourth kind): the W recurrence on s = 2x - 1
# (W*_0 = 1, W*_1 = 4x - 1, W*_k = 2s W*_{k-1} - W*_{k-2});
# n < 0 degrades to 0.


@triton.jit
def shifted_chebyshev_polynomial_w_func(
    x_ptr, n_ptr, out_ptr, n_elements, MAXDEG: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    n = tl.load(n_ptr + offsets, mask=mask, other=0).to(tl.int32)

    s = 2.0 * x - 1.0
    res = tl.where(n == 0, 1.0, 2.0 * s + 1.0)
    res = tl.where(n < 0, 0.0, res)
    p0 = tl.zeros((BLOCK_SIZE,), tl.float32) + 1.0
    p1 = 2.0 * s + 1.0
    for k in range(2, MAXDEG + 1):
        p2 = 2.0 * s * p1 - p0
        p0 = p1
        p1 = p2
        res = tl.where(n == k, p2, res)

    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def special_shifted_chebyshev_polynomial_w(x, n):
    if not isinstance(n, torch.Tensor):
        n = torch.full((), n, dtype=torch.int64, device=x.device)
    x_b, n_b = torch.broadcast_tensors(x, n.to(torch.int64))
    x_c = x_b.contiguous()
    n_c = n_b.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return out
    maxdeg = max(int(n_c.max().item()), 1)
    grid = (triton.cdiv(n_elements, 1024),)
    shifted_chebyshev_polynomial_w_func[grid](
        x_c, n_c, out, n_elements, MAXDEG=maxdeg, BLOCK_SIZE=1024
    )
    return out


def bench_special_shifted_chebyshev_polynomial_w(scale):
    n = 2
    x = torch.rand(512 * scale, dtype=torch.float32) * 2.0 - 0.5
    return benchmark.compare_providers(
        f"special_shifted_chebyshev_polynomial_w(scale={scale})",
        {
            "torch": lambda: torch.special.shifted_chebyshev_polynomial_w(x, n),
            "triton-riscv": lambda: special_shifted_chebyshev_polynomial_w(x, n),
        },
        rtol=1e-05,
        atol=1e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [335923, 429981, 547554]:
        bench_special_shifted_chebyshev_polynomial_w(scale)
