from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch

import triton.language as tl
import triton

# From python/examples/flaggems/bucketize.py.


@triton.jit
def _bound_kernel(
    values_ptr,
    bounds_ptr,
    out_ptr,
    n,
    nb,
    RIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    value = tl.load(values_ptr + offs, mask=mask, other=0).to(tl.float32)
    lo = tl.zeros([BLOCK], dtype=tl.int32)
    hi = tl.full([BLOCK], nb, dtype=tl.int32)
    for _step in range(16):
        active = lo < hi
        mid = (lo + hi) // 2
        bound = tl.load(bounds_ptr + mid, mask=mid < nb, other=0).to(tl.float32)
        go_hi = bound <= value if RIGHT else bound < value
        lo = tl.where(active & go_hi, mid + 1, lo)
        hi = tl.where(active & ~go_hi, mid, hi)
    tl.store(out_ptr + offs, lo.to(tl.int64), mask=mask)


def _bounded(values, boundaries, right=False):
    flat = values.reshape(-1).contiguous()
    bounds = boundaries.contiguous().to(torch.float32)
    out = torch.empty(flat.shape, dtype=torch.int64, device=values.device)
    if flat.numel():
        block = 128
        _bound_kernel[(triton.cdiv(flat.numel(), block),)](
            flat.to(torch.float32),
            bounds,
            out,
            flat.numel(),
            bounds.numel(),
            RIGHT=right,
            BLOCK=block,
        )
    return out.view(values.shape)


def searchsorted(
    sorted_sequence, self, *, out_int32=False, right=False, side="left", sorter=None
):
    if side == "right":
        right = True
    if sorter is not None:
        sorted_sequence = sorted_sequence.gather(-1, sorter)
    result = _bounded(self, sorted_sequence, right=right)
    return result.to(torch.int32) if out_int32 else result


def bench_searchsorted(rows):
    torch.manual_seed(99)
    bounds = torch.linspace(-3, 3, 256)
    x = torch.randn(rows, 32)
    return benchmark.compare_providers(
        f"searchsorted(rows={rows})",
        {
            "torch": lambda: torch.searchsorted(bounds, x),
            "triton-riscv": lambda: searchsorted(bounds, x),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [826624, 1058078, 1347397]:
        bench_searchsorted(rows)
