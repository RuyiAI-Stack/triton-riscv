"""Argument validation shared by the sparse compressed-layout constructors.

Ported from FlagGems ``ops/_validate_sparse_csc_tensor_args.py`` (the
``_validate_metadata`` host checks), serving
``aten::_validate_sparse_compressed_tensor_args`` and the BSC/CSR/CSC/BSR
validator family.  The upstream content check runs as a Triton
``device_assert`` kernel; here the same bounds/ordering walk is done on the
host in Python, keeping the exact upstream error types and messages for
every host-side check.
"""

import itertools
import operator

import torch

_INDICES_MESSAGE = (
    "invalid sparse compressed indices: bounds, endpoints, or sorted distinct entries"
)


def _check_indices(is_crow, compressed_idx, plain_idx, cdim, dim, nnz):
    """Host-side port of the upstream index-content check.

    Walks every compressed segment exactly like the upstream Triton kernel:
    offsets must be ordered, within ``[0, nnz]``, cover full rows/columns,
    and the plain indices must be in ``[0, dim)`` and strictly increasing
    inside each segment (segments of a single element skip the predecessor
    check).  With ``cdim == 0`` only the plain coordinate bounds are checked.
    """
    if cdim == 0 and nnz == 0:
        return None
    comp = compressed_idx
    plain = plain_idx
    for batch in _batch_indices(comp.shape[:-1]):
        cview = comp[batch]
        pview = plain[batch]
        if cdim == 0:
            for v in pview.tolist():
                if v < 0 or v >= dim:
                    raise RuntimeError(_INDICES_MESSAGE)
            continue
        if int(cview[0]) != 0:
            raise RuntimeError(_INDICES_MESSAGE)
        if int(cview[cdim]) != nnz:
            raise RuntimeError(_INDICES_MESSAGE)
        for r in range(cdim):
            lo = int(cview[r])
            hi = int(cview[r + 1])
            if not (0 <= lo <= hi <= nnz) or hi - lo > dim:
                raise RuntimeError(_INDICES_MESSAGE)
            for i in range(lo, hi):
                v = int(pview[i])
                if v < 0 or v >= dim:
                    raise RuntimeError(_INDICES_MESSAGE)
                if i > lo and int(pview[i - 1]) >= v:
                    raise RuntimeError(_INDICES_MESSAGE)
    return None


def _batch_indices(batch_shape):
    return itertools.product(*(range(extent) for extent in batch_shape))


def _validate_metadata(
    compressed_indices, plain_indices, values, size, layout, check_pinning
):
    if layout not in (
        torch.sparse_csr,
        torch.sparse_csc,
        torch.sparse_bsr,
        torch.sparse_bsc,
    ):
        raise RuntimeError(
            "layout must be SparseCsr, SparseCsc, SparseBsr or SparseBsc"
        )
    row_major = layout in (torch.sparse_csr, torch.sparse_bsr)
    blocked = layout in (torch.sparse_bsr, torch.sparse_bsc)
    cname, pname = (
        ("crow_indices", "col_indices")
        if row_major
        else ("ccol_indices", "row_indices")
    )
    for tensor, name in (
        (plain_indices, pname),
        (compressed_indices, cname),
        (values, "values"),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if tensor.layout != torch.strided:
            raise RuntimeError(f"expected {name} to be a strided tensor")
    batch_ndim = compressed_indices.ndim - 1
    block_ndim = 2 if blocked else 0
    dense_ndim = values.ndim - batch_ndim - block_ndim - 1
    if batch_ndim < 0:
        raise RuntimeError(f"{cname} must have dimensionality >= 1")
    if compressed_indices.ndim != plain_indices.ndim:
        raise RuntimeError(f"{cname} and {pname} dimensionalities must be equal")
    if dense_ndim < 0:
        raise RuntimeError(
            "values must have dimensionality > sum of batch and block dimensionalities"
        )
    # ATen skips the plain-index stride check only when it has no elements.
    # Compressed indices must retain unit last stride even for zero batches.
    if plain_indices.numel() != 0 and plain_indices.stride(-1) != 1:
        raise RuntimeError(f"expected {pname} to be a contiguous tensor per batch")
    if compressed_indices.stride(-1) != 1:
        raise RuntimeError(f"expected {cname} to be a contiguous tensor per batch")
    size = tuple(operator.index(extent) for extent in size)
    if len(size) != batch_ndim + 2 + dense_ndim:
        raise RuntimeError(
            "tensor dimensionality must be sum of batch, base, and dense dimensionalities"
        )
    batch_shape = size[:batch_ndim]
    if any(
        t.shape[:batch_ndim] != batch_shape
        for t in (compressed_indices, plain_indices, values)
    ):
        raise RuntimeError(
            "all batch dimensions must be equal to tensor batch dimensions"
        )
    br = max(1, values.shape[batch_ndim + 1]) if blocked else 1
    bc = max(1, values.shape[batch_ndim + 2]) if blocked else 1
    rows, cols = size[batch_ndim : batch_ndim + 2]
    if rows < 0 or cols < 0 or rows % br or cols % bc:
        raise RuntimeError(
            "tensor shape must be nonnegative and divisible by the values blocksize"
        )
    cdim, dim = (rows // br, cols // bc) if row_major else (cols // bc, rows // br)
    nnz = values.shape[batch_ndim]
    if compressed_indices.shape[-1] != cdim + 1:
        raise RuntimeError(f"{cname}.shape[-1] must equal the compressed dimension + 1")
    if plain_indices.shape[-1] != nnz:
        raise RuntimeError(f"{pname}.shape[-1] must equal nnz as defined by values")
    if compressed_indices.dtype != plain_indices.dtype or plain_indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise RuntimeError("indices must have the same int32 or int64 dtype")
    if (
        compressed_indices.device != plain_indices.device
        or compressed_indices.device != values.device
    ):
        raise RuntimeError("device of indices must match device of values")
    if check_pinning is not False:
        if (
            compressed_indices.is_pinned() != plain_indices.is_pinned()
            or compressed_indices.is_pinned() != values.is_pinned()
        ):
            raise RuntimeError(
                "memory pinning of indices must match memory pinning of values"
            )
    if compressed_indices.is_meta:
        if nnz:
            raise RuntimeError("expected nnz to be 0 for sparse meta tensor")
        return None
    _check_indices(row_major, compressed_indices, plain_indices, cdim, dim, nnz)
    return None


def _validate_sparse_compressed_tensor_args(
    compressed_indices, plain_indices, values, size, layout, check_pinning=None
):
    return _validate_metadata(
        compressed_indices,
        plain_indices,
        values,
        size,
        layout,
        check_pinning,
    )
