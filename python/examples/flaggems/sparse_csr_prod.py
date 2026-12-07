"""Ported from FlagGems ``ops/sparse_csr_prod.py``.

The operator reduces a 2-D sparse CSR tensor along ``dim`` and returns another
sparse CSR tensor. Exactly like the sum sibling, only stored entries
participate: an implicit (unstored) zero is *not* multiplied in, which is why
the result structure follows the layout and not the values. Storing an explicit
zero does drive the product to zero, as it would in a dense reduction.

* ``dim=[1]`` (row reduction) keeps one entry per row that stores at least one
  value, at column 0. Rows are contiguous CSR segments, so the kernel walks
  the segment and multiplies.
* ``dim=[0]`` (column reduction) keeps one entry per column that stores at
  least one value, in ascending column order. Products cannot be accumulated
  with atomics, so the payload is stably sorted by column first; every
  column's segment is then contiguous and one program per column multiplies
  it.
* ``dim=[0, 1]`` (or an empty ``dim``) folds everything into one entry,
  present only when the input stores anything at all.

That "stored, not nonzero" distinction is why the kernels write a per-row /
per-column touch count alongside the accumulated value instead of deriving
the output structure from the reduced numbers.
"""

import torch
import triton
import triton.language as tl

from .sort import sort

_BLOCK = 256

# Integer payloads multiply exactly in their own width, so the kernels
# accumulate them in int64; every float payload keeps the fp32 accumulator
# the native-width kernels used.
_INT_VAL_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
}


def _prod_acc_dtype(dtype):
    """(torch buffer, Triton constexpr) accumulator pair for ``dtype``."""
    if dtype in _INT_VAL_DTYPES:
        return torch.int64, tl.int64
    return torch.float32, tl.float32


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _row_prod_kernel(
    crow_ptr, val_ptr, out_ptr, cnt_ptr, BLOCK: tl.constexpr, DTYPE: tl.constexpr
):
    """One program per row: multiply the row's contiguous payload segment."""
    r = tl.program_id(0)
    lo = tl.load(crow_ptr + r)
    n = tl.load(crow_ptr + r + 1) - lo

    acc = tl.full((), 1, dtype=DTYPE)
    off = 0
    while off < n:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        part = tl.reduce(
            tl.load(val_ptr + lo + idx, mask=mask, other=1).to(DTYPE),
            0,
            _mul,
        )
        acc *= part
        off += BLOCK

    tl.store(out_ptr + r, acc)
    tl.store(cnt_ptr + r, tl.where(n > 0, 1, 0))


@triton.jit
def _column_segment_prod_kernel(
    prefix_ptr,
    count_ptr,
    col_ptr,
    val_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """One program per kept column: multiply its contiguous sorted segment."""
    i = tl.program_id(0)
    column = tl.load(col_ptr + i)
    n = tl.load(count_ptr + column)
    lo = tl.load(prefix_ptr + column) - n

    acc = tl.full((), 1, dtype=DTYPE)
    off = 0
    while off < n:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        part = tl.reduce(
            tl.load(val_ptr + lo + idx, mask=mask, other=1).to(DTYPE),
            0,
            _mul,
        )
        acc *= part
        off += BLOCK

    tl.store(out_ptr + i, acc)


@triton.jit
def _col_count_kernel(col_ptr, cnt_ptr, N, BLOCK: tl.constexpr):
    """Count stored entries per column."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    c = tl.load(col_ptr + idx, mask=mask, other=0).to(tl.int64)
    tl.atomic_add(cnt_ptr + c, 1, mask=mask)


@triton.jit
def _total_prod_kernel(val_ptr, out_ptr, N, BLOCK: tl.constexpr, DTYPE: tl.constexpr):
    """Fold the whole payload into one value (single program)."""
    acc = tl.full((), 1, dtype=DTYPE)
    off = 0
    while off < N:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        part = tl.reduce(tl.load(val_ptr + idx, mask=mask, other=1).to(DTYPE), 0, _mul)
        acc *= part
        off += BLOCK
    tl.store(out_ptr, acc)


def _normalise_dims(dim, ndim=2):
    """Validate ``dim`` against the two dimensions CSR supports."""
    dims = list(dim)
    if not dims:
        return {0, 1}
    normalised = []
    for d in dims:
        d = int(d)
        if d < 0:
            d += ndim
        if not 0 <= d < ndim:
            raise RuntimeError(
                "dimension out of range for a 2-D sparse CSR tensor: " + str(d)
            )
        normalised.append(d)
    if len(set(normalised)) != len(normalised):
        raise RuntimeError("dim lists duplicate entries: " + str(dims))
    if set(normalised) not in ({0}, {1}, {0, 1}):
        raise RuntimeError(
            "sparse CSR prod supports reducing dim [0], [1], [0, 1] or [], "
            "got " + str(dims)
        )
    return set(normalised)


def sparse_csr_prod(self, dim, keepdim=False, *, dtype=None):
    """Multiply a sparse CSR tensor along ``dim``, returning sparse CSR."""
    if self.layout != torch.sparse_csr:
        raise RuntimeError("_sparse_csr_prod expects a sparse CSR input")
    if not keepdim:
        raise RuntimeError(
            "reduction operations on CSR tensors with keepdim=False is unsupported"
        )
    if self.dim() != 2 or self.dense_dim() != 0:
        raise RuntimeError(
            "_sparse_csr_prod supports 2-D CSR tensors with scalar payloads only"
        )

    dims = _normalise_dims(dim)
    crow = self.crow_indices()
    col = self.col_indices()
    values = self.values()
    rows, cols = self.shape[-2], self.shape[-1]
    nnz = values.numel()
    out_dtype = values.dtype if dtype is None else dtype
    device = values.device

    if dtype is not None and out_dtype != values.dtype:
        values = values.to(out_dtype)

    acc_t, acc_const = _prod_acc_dtype(values.dtype)

    if dims == {1}:
        # Integer payloads multiply in their own width; float payloads keep
        # the native kernel's fp32 accumulator width.
        row_prod_acc = torch.empty(rows, dtype=acc_t, device=device)
        touched = torch.empty(rows, dtype=torch.int64, device=device)
        if rows:
            _row_prod_kernel[(rows,)](
                crow, values, row_prod_acc, touched, BLOCK=_BLOCK, DTYPE=acc_const
            )
        row_prod = row_prod_acc.to(out_dtype)
        # Empty rows survive: the output crow mirrors the input layout with
        # one entry per storing row at its original row position.
        keep = touched.bool()
        kept = row_prod[keep]
        new_crow = torch.zeros(rows + 1, dtype=crow.dtype, device=device)
        torch.cumsum(keep.to(crow.dtype), 0, out=new_crow[1:])
        new_col = torch.zeros(int(keep.sum()), dtype=col.dtype, device=device)
        return torch.sparse_csr_tensor(
            new_crow, new_col, kept, (rows, 1), dtype=out_dtype
        )

    if dims == {0}:
        # Stably sort the payload by column so each column owns one
        # contiguous segment -- products have no atomic primitive, so
        # segments are folded sequentially one program at a time.
        order = (
            sort(col)[1] if nnz else torch.empty(0, dtype=torch.int64, device=device)
        )
        sorted_values = values[order] if nnz else values
        counts = torch.zeros(cols, dtype=torch.int64, device=device)
        if nnz:
            grid = (triton.cdiv(nnz, _BLOCK),)
            _col_count_kernel[grid](col, counts, nnz, BLOCK=_BLOCK)
        # Inclusive prefix sum gives each column's segment end; subtract its
        # count inside the reduction kernel to find the segment start.
        prefix = torch.cumsum(counts, 0) if cols else counts
        keep = (
            torch.nonzero(counts).reshape(-1)
            if cols
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        kept = torch.empty(keep.numel(), dtype=out_dtype, device=device)
        if keep.numel():
            _column_segment_prod_kernel[(keep.numel(),)](
                prefix,
                counts,
                keep,
                sorted_values,
                kept,
                BLOCK=_BLOCK,
                DTYPE=acc_const,
            )
        new_col = keep.to(col.dtype)
        new_crow = torch.zeros(2, dtype=crow.dtype, device=device)
        new_crow[1] = keep.numel()
        return torch.sparse_csr_tensor(
            new_crow, new_col, kept, (1, cols), dtype=out_dtype
        )

    # Fully reduced: a single stored value, present only if anything is
    # stored.  With nothing stored the native kernel still allocates a 0-d
    # value buffer (zero-filled) but leaves the descriptor empty
    # (crow = [0, 0]).
    new_crow = torch.zeros(2, dtype=crow.dtype, device=device)
    if nnz:
        kept = torch.empty(1, dtype=out_dtype, device=device)
        _total_prod_kernel[(1,)](values, kept, nnz, BLOCK=_BLOCK, DTYPE=acc_const)
        new_crow[1] = 1
        new_col = torch.zeros(1, dtype=col.dtype, device=device)
    else:
        kept = torch.zeros((), dtype=out_dtype, device=device)
        new_col = torch.empty(0, dtype=col.dtype, device=device)
    return torch.sparse_csr_tensor(new_crow, new_col, kept, (1, 1), dtype=out_dtype)
