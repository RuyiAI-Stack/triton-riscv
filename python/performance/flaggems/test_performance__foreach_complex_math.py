import sys
from pathlib import Path

import triton
import triton.language as tl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def c_exp(re, im):
    r = tl.exp(re)
    return r * tl.cos(im), r * tl.sin(im)


@triton.jit
def _complex_exp_kernel(re_ptr, im_ptr, out_re, out_im, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n
    re = tl.load(re_ptr + offsets, mask=valid, other=0.0)
    im = tl.load(im_ptr + offsets, mask=valid, other=0.0)
    real, imag = c_exp(re, im)
    tl.store(out_re + offsets, real, mask=valid)
    tl.store(out_im + offsets, imag, mask=valid)


def complex_exp(z):
    re = z.real.contiguous()
    im = z.imag.contiguous()
    out_re, out_im = torch.empty_like(re), torch.empty_like(im)
    n = re.numel()
    _complex_exp_kernel[(triton.cdiv(n, 1024),)](re, im, out_re, out_im, n, BLOCK=1024)
    return torch.complex(out_re, out_im)


def bench__foreach_complex_math(shape):
    z = torch.empty(shape, dtype=torch.complex64, device="cpu")
    z.real.uniform_(0, 1)
    z.imag.uniform_(0, 1)
    benchmark.compare_providers(
        f"foreach_complex_exp(shape={shape})",
        {
            "torch": lambda: torch.exp(z),
            "triton-riscv": lambda: complex_exp(z),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(30408704,), (29696, 1280), (29, 1024, 1536)]:
        bench__foreach_complex_math(shape)
