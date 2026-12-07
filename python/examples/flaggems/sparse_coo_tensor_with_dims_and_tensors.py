"""Ported from FlagGems ``ops/sparse_coo_tensor_with_dims_and_tensors.py``.

The operator assembles a sparse COO tensor from an explicit
``(indices, values)`` payload, recording the requested sparse/dense dimension
split and logical ``size``.  The device work that genuinely exists is limited
to an exact elementwise dtype cast of ``values`` when the request dtype
differs from the storage dtype -- everything else is host-side assembly over
the caller's buffers, which is what makes this operator overhead bound.  The
assembly itself delegates to the native ``aten`` constructor (the same
primitive the upstream FlagGems implementation redispatches to): it aliases
the caller's payload, skips index validation and forwards the
``is_coalesced`` flag verbatim.

The upstream autograd wrapper is not carried over: the house port serves
plain (non-differentiated) payloads, matching the sibling constructor
modules.
"""

import torch

_WITH_TENSORS = torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors
_SPARSE_COO = torch.sparse_coo


def sparse_coo_tensor_with_dims_and_tensors(
    sparse_dim,
    dense_dim,
    size,
    indices,
    values,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    is_coalesced=None,
):
    """Build a sparse COO tensor from explicit indices and values."""
    if layout is not None and layout is not _SPARSE_COO:
        raise RuntimeError(
            "_sparse_coo_tensor_with_dims_and_tensors expected sparse_coo "
            "layout but got " + str(layout).replace("torch.", "")
        )
    # Forward every request attribute so the constructor resolves storage on
    # the caller's buffers instead of re-deriving it.  A None is_coalesced
    # keeps the native default (False).
    target_device = values.device if device is None else torch.device(device)
    return _WITH_TENSORS(
        sparse_dim,
        dense_dim,
        list(size),
        indices,
        values,
        dtype=dtype,
        layout=_SPARSE_COO,
        device=target_device,
        pin_memory=pin_memory,
        is_coalesced=is_coalesced,
    )
