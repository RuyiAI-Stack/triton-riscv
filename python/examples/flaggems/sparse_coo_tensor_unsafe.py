"""Ported from FlagGems ``ops/sparse_coo_tensor_unsafe.py``.

The unsafe COO constructor assembles a ``torch.sparse_coo`` layout tensor
from already-materialised ``(indices, values)`` components **without
validating** the index/size consistency -- indices may be unsorted, contain
duplicates, or point outside ``size``; that is the only difference from the
validated ``torch.sparse_coo_tensor`` constructor.

Unlike the compressed family the native unsafe COO constructor accepts a
missing ``device`` kwarg and silently ignores a ``dtype`` that differs from
the payload (the payload dtype wins), so this wrapper mirrors exactly that:
the payload is passed through untouched and ``dtype`` is overridden with the
payload's own dtype.
"""

from .sparse_coo_tensor_with_dims_and_tensors import (
    sparse_coo_tensor_with_dims_and_tensors,
)


def sparse_coo_tensor_unsafe(
    indices=None,
    values=None,
    size=None,
    *,
    dtype=None,
    device=None,
    pin_memory=None,
):
    # Delegate to the low-level COO constructor; the native unsafe
    # constructor ignores `dtype` and keeps the payload dtype, so the
    # payload's dtype is forwarded explicitly.
    return sparse_coo_tensor_with_dims_and_tensors(
        indices.shape[0],
        values.dim() - 1,
        size,
        indices,
        values,
        dtype=values.dtype,
        device=values.device if device is None else device,
        pin_memory=pin_memory,
        is_coalesced=False,
    )
