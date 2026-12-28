import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_INT_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


@triton.jit
def irshift_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x >> y, mask=mask)


@triton.jit
def irshift_transposed_kernel(
    x_ptr,
    y_ptr,
    rows,
    cols,
    TILE: tl.constexpr,
    FULL_TILES: tl.constexpr,
):
    col = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    row = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    # Load each tile along its contiguous dimension. Only transpose the RHS tile.
    x_ptrs = x_ptr + col[:, None] * rows + row[None, :]
    y_ptrs = y_ptr + row[:, None] * cols + col[None, :]
    if FULL_TILES:
        x = tl.load(x_ptrs)
        y = tl.load(y_ptrs)
        tl.store(x_ptrs, x >> tl.trans(y))
    else:
        x_mask = (col[:, None] < cols) & (row[None, :] < rows)
        y_mask = (row[:, None] < rows) & (col[None, :] < cols)
        x = tl.load(x_ptrs, mask=x_mask, other=0)
        y = tl.load(y_ptrs, mask=y_mask, other=0)
        tl.store(x_ptrs, x >> tl.trans(y), mask=x_mask)


def __irshift__(self: torch.Tensor, other) -> torch.Tensor:
    """In-place elementwise arithmetic right shift: self >>= other."""
    if self.dtype not in _INT_DTYPES:
        raise TypeError(
            "__irshift__ only supports integer dtypes "
            f"(uint8/int8/int16/int32/int64), got {self.dtype}"
        )
    if not torch.is_tensor(other):
        other = torch.tensor(other, dtype=self.dtype, device=self.device)
    # torch casts the other operand down to self's dtype for in-place shifts.
    B = other.to(self.dtype)
    if tuple(B.shape) != tuple(self.shape):
        B = B.expand(self.shape)
    B_c = B.contiguous()

    n_elements = self.numel()
    if n_elements == 0:
        return self

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    if self.is_contiguous():
        irshift_kernel[grid](self, B_c, self, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return self

    # Both views are dense and equally sized here. Overlapping byte ranges
    # need the temporary below so writes never clobber unread shift counts.
    if (
        self.ndim == 2
        and self.stride() == (1, self.size(0))
        and not self.is_neg()
        and abs(self.data_ptr() - B_c.data_ptr()) >= self.nbytes
    ):
        rows, cols = self.shape
        tile = 32
        tile_grid = (triton.cdiv(cols, tile), triton.cdiv(rows, tile))
        irshift_transposed_kernel[tile_grid](
            self,
            B_c,
            rows,
            cols,
            TILE=tile,
            FULL_TILES=rows % tile == 0 and cols % tile == 0,
        )
        torch.autograd.graph.increment_version(self)
        return self

    tmp = self.contiguous()
    irshift_kernel[grid](tmp, B_c, tmp, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    self.copy_(tmp)
    return self


def bench___irshift__(shape):
    x = torch.randint(-128, 128, shape, device="cpu", dtype=torch.int32)
    y = torch.randint(0, 4, shape, device="cpu", dtype=torch.int32)
    rows, cols = shape
    x_torch = torch.empty((cols, rows), device="cpu", dtype=x.dtype).t()
    x_triton = torch.empty_like(x_torch)
    benchmark.compare_providers(
        f"__irshift__(transposed input={shape})",
        {
            "torch": lambda: x_torch.bitwise_right_shift_(y),
            "triton-riscv": lambda: __irshift__(x_triton, y),
        },
        prepare={
            "torch": lambda: x_torch.copy_(x),
            "triton-riscv": lambda: x_triton.copy_(x),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(122880, 2048), (76800, 4096), (46080, 8192)]:
        bench___irshift__(shape)
