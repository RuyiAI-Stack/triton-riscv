import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def special_entr_func(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)

    res = -x * tl.log(x)
    res = tl.where(x == 0.0, 0.0, res)
    res = tl.where(x < 0.0, float("-inf"), res)

    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


def special_entr(A):
    A_c = A.contiguous()
    out = torch.empty_like(A_c)
    n_elements = A_c.numel()
    if n_elements == 0:
        return out
    grid = (triton.cdiv(n_elements, 1024),)
    special_entr_func[grid](A_c, out, n_elements, BLOCK_SIZE=1024)
    return out


def bench_special_entr(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(0.125, 0.875)
    benchmark.compare_providers(
        f"special_entr(shape={shape})",
        {
            "torch": lambda: torch.special.entr(x),
            "triton-riscv": lambda: special_entr(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(251658240,), (245760, 1280), (240, 1024, 1536)]:
        bench_special_entr(shape)
