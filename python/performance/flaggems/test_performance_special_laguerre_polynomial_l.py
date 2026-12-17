from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl

# Laguerre L_n via L_0 = 1, L_1 = 1 - x,
# L_k = ((2k - 1 - x) L_{k-1} - (k-1) L_{k-2}) / k; n < 0 degrades to 0.


@triton.jit
def _laguerre_flat_tensor_tensor_kernel(
    x_ptr, n_ptr, out_ptr, n_elements, MAXDEG: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    n = tl.load(n_ptr + offsets, mask=mask, other=0).to(tl.int32)

    res = tl.where(n == 0, 1.0, 1.0 - x)
    res = tl.where(n < 0, 0.0, res)
    p0 = tl.zeros((BLOCK_SIZE,), tl.float32) + 1.0
    p1 = 1.0 - x
    for k in range(2, MAXDEG + 1):
        p2 = ((2.0 * k - 1.0 - x) * p1 - (k - 1) * p0) / k
        p0 = p1
        p1 = p2
        res = tl.where(n == k, p2, res)

    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def special_laguerre_polynomial_l(x, n):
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
    _laguerre_flat_tensor_tensor_kernel[grid](
        x_c, n_c, out, n_elements, MAXDEG=maxdeg, BLOCK_SIZE=1024
    )
    return out


def bench_special_laguerre_polynomial_l(scale):
    n = 2
    x = torch.rand(512 * scale, dtype=torch.float32) * 10.0
    return benchmark.compare_providers(
        f"special_laguerre_polynomial_l(scale={scale})",
        {
            "torch": lambda: torch.special.laguerre_polynomial_l(x, n),
            "triton-riscv": lambda: special_laguerre_polynomial_l(x, n),
        },
        rtol=1e-05,
        atol=1e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [315692, 404085, 514577]:
        bench_special_laguerre_polynomial_l(scale)
