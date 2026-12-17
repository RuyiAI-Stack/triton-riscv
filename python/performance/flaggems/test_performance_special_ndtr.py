import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def ndtr_func(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)

    t = -x * 0.70710678118654752440
    # the series seed must not read t's value: t * 0.0 is nan at -inf.
    s0 = tl.zeros((BLOCK_SIZE,), tl.float32) + 1.0
    tt = s0
    for k in range(1, 12):
        tt = tt * (-(2.0 * k - 1.0) / (2.0 * t * t))
        s0 = s0 + tt
    asym = tl.exp(-t * t) / (t * 1.7724538509055159) * s0
    erfc_t = tl.where(t > 2.85, asym, 1.0 - libdevice.erf(t))
    res = 0.5 * erfc_t

    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def special_ndtr(A):
    A_c = A.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    if n_elements == 0:
        return out
    grid = (triton.cdiv(n_elements, 1024),)
    ndtr_func[grid](A_c, out, n_elements, BLOCK_SIZE=1024)
    return out


def bench_special_ndtr(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"special_ndtr(shape={shape})",
        {
            "torch": lambda: torch.special.ndtr(x),
            "triton-riscv": lambda: special_ndtr(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(94371840,), (92160, 1280), (90, 1024, 1536)]:
        bench_special_ndtr(shape)
