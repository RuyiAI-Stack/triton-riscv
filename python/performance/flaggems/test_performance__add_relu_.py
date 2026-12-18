import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _add_relu_kernel(a_ptr, b_ptr, out_ptr, n_elements, alpha, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0)
    res = a + alpha * b
    tl.store(out_ptr + offsets, tl.where(res > 0, res, 0.0), mask=mask)


@triton.jit
def _add_relu_transposed_rhs_kernel(
    a_ptr, b_ptr, rows, cols, alpha, TILE: tl.constexpr, FULL_TILES: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    # Read both tiles along their contiguous dimension, then transpose only B's tile.
    a_ptrs = a_ptr + row[:, None] * cols + col[None, :]
    b_ptrs = b_ptr + col[:, None] * rows + row[None, :]
    if FULL_TILES:
        a_mask = None
        b_mask = None
    else:
        a_mask = (row[:, None] < rows) & (col[None, :] < cols)
        b_mask = (col[:, None] < cols) & (row[None, :] < rows)
    a = tl.load(a_ptrs, mask=a_mask)
    b = tl.load(b_ptrs, mask=b_mask)
    res = a + alpha * tl.trans(b)
    tl.store(a_ptrs, tl.where(res > 0, res, 0.0), mask=a_mask)


def _add_relu_(A, B, *, alpha=1):
    """In-place relu(A + alpha * B); A is mutated and returned.

    Note: aten::_add_relu_ has no alpha parameter -- the coefficient is a
    FlagGems extension; the default alpha=1 is the aten behavior.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise ValueError("_add_relu_ expects two tensors")
    if B.device != A.device:
        B = B.to(A.device)
    if not A.is_contiguous():
        raise AssertionError("_add_relu_ requires a contiguous tensor")
    b = B.to(A.dtype).expand(A.shape)
    n = A.numel()
    if not n:
        return A

    # These dense views have equal byte lengths. Overlap requires copying B
    # before any tile writes to A, e.g. when B is A.t().
    if (
        A.ndim == 2
        and not b.is_contiguous()
        and b.stride() == (1, A.size(0))
        and not b.is_neg()
        and abs(A.data_ptr() - b.data_ptr()) >= A.nbytes
    ):
        rows, cols = A.shape
        tile = 32
        grid = (triton.cdiv(rows, tile), triton.cdiv(cols, tile))
        _add_relu_transposed_rhs_kernel[grid](
            A,
            b,
            rows,
            cols,
            float(alpha),
            TILE=tile,
            FULL_TILES=rows % tile == 0 and cols % tile == 0,
        )
    else:
        b = b.contiguous()
        _add_relu_kernel[(triton.cdiv(n, 1024),)](A, b, A, n, float(alpha), BLOCK=1024)
    return A


def bench__add_relu_(shape):
    rows, cols = shape
    x = torch.empty(shape, dtype=torch.float32, device="cpu").uniform_(-1, 1)
    y = torch.empty((cols, rows), dtype=x.dtype, device=x.device).uniform_(-1, 1).t()
    x_torch = torch.empty_like(x)
    x_triton = torch.empty_like(x)
    benchmark.compare_providers(
        f"_add_relu_(shape={shape}, transposed rhs)",
        {
            "torch": lambda: torch.ops.aten._add_relu_(x_torch, y),
            "triton-riscv": lambda: _add_relu_(x_triton, y),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(131072, 2048), (81920, 4096), (49152, 8192)]:
        bench__add_relu_(shape)
