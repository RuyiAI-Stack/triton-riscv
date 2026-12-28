from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def _powsum_kernel(x_ptr, out_ptr, n, ord, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
    tl.store(out_ptr + offs, tl.exp(ord * tl.log(tl.abs(x) + 1.0e-30)), mask=mask)


def linalg__powsum(inp, ord=2, dim=None, keepdim=False, *, dtype=None):
    work = inp if dtype is None else inp.to(dtype)
    flat = work.reshape(-1).contiguous()
    powered = torch.empty_like(flat, dtype=torch.float32)
    n = flat.numel()
    if n:
        block = 256
        _powsum_kernel[(triton.cdiv(n, block),)](
            flat, powered, n, float(ord), BLOCK=block
        )
    powered = powered.view(work.shape)
    if dim is None:
        result = powered.sum()
        return result.view([1] * work.ndim) if keepdim else result
    return powered.sum(dim=dim, keepdim=keepdim)


def bench_linalg__powsum(scale):
    torch.manual_seed(99)
    x = torch.randn(6 * scale)
    return benchmark.compare_providers(
        f"linalg__powsum(scale={scale})",
        {
            "torch": lambda: x.square().sum(),
            "triton-riscv": lambda: linalg__powsum(x, 2),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [50910336, 65165230, 82983847]:
        bench_linalg__powsum(scale)
