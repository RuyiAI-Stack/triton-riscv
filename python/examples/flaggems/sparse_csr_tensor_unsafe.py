"""Ported from FlagGems ``ops/sparse_csr_tensor_unsafe.py``.

The unsafe CSR constructor assembles a ``torch.sparse_csr`` layout tensor
from already-materialised ``(crow_indices, col_indices, values)`` components
**without validating** the compressed-row / column indices -- that is the
only difference from the validated ``torch.sparse_csr_tensor`` constructor,
whose index checks are delegated to ``aten::_validate_compressed_sparse_indices``.

The only device-side work a call can request is the dtype conversion of the
payload, performed by the Triton ``_cast_kernel`` below before the assembly.
The native unsafe constructor performs no conversion itself -- it requires
``values.dtype`` to already match the requested ``dtype`` -- and it needs an
explicit ``device`` (it fails its internal device check when the kwarg is
omitted), both of which this wrapper handles.  Assembly goes through the
sibling ``aten::_sparse_compressed_tensor_unsafe`` constructor (the same
underlying kernel, verified equivalent for valid, invalid and empty
components) so this module never re-enters itself.
"""

import torch
import triton
import triton.language as tl

_COMPRESSED_UNSAFE = torch.ops.aten._sparse_compressed_tensor_unsafe

_BLOCK = 1024


@triton.jit
def _cast_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    """Elementwise cast of the payload values into the requested dtype."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, x.to(dst_ptr.dtype.element_ty), mask=mask)


def sparse_csr_tensor_unsafe(
    crow_indices,
    col_indices,
    values,
    size,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    out_values = values
    if dtype is not None and out_values.dtype != dtype:
        out_values = torch.empty(
            out_values.shape, dtype=dtype, device=out_values.device
        )
        n = values.numel()
        if n:
            grid = (triton.cdiv(n, _BLOCK),)
            _cast_kernel[grid](values, out_values, n, BLOCK=_BLOCK)

    if device is not None and out_values.device != torch.device(device):
        out_values = out_values.to(device)

    # The unsafe constructor infers neither the target device nor the dtype
    # from the values: without an explicit device kwarg it fails the internal
    # values/compressed-instance device check, and without a dtype kwarg it
    # defaults the sparse tensor to float32 and then rejects any other values
    # dtype.  Pass the (possibly converted) values' device and dtype whenever
    # the caller did not specify one.
    return _COMPRESSED_UNSAFE(
        crow_indices,
        col_indices,
        out_values,
        size,
        dtype=out_values.dtype,
        layout=torch.sparse_csr if layout is None else layout,
        device=out_values.device if device is None else device,
        pin_memory=pin_memory,
    )
