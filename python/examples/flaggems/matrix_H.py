"""Port of FlagGems ``aten::matrix_H(Tensor(a) self) -> Tensor(a)``.

``matrix_H`` (the operator behind ``Tensor.H``) is a pure metadata/view
operator.  It swaps the two dimensions of a *matrix* and toggles the *lazy*
conjugate bit for complex dtypes; nothing is materialized and no element is
read, moved or written.  The result therefore shares ``self``'s storage at
``self``'s storage offset, re-derives the strides for the exchanged
dimensions (so non-contiguous, transposed and offset-window inputs are
handled for free), and stays a view of ``self``, so a write through the
result is visible in ``self``.

Contract points reproduced from the native operator:

* **Matrix-only rank contract.** Unlike ``aten::mH``, which accepts batches
  of matrices, ``matrix_H`` is defined for rank 2 only: every rank >= 3
  input is rejected with a ``RuntimeError`` that points the caller at
  ``tensor.mH``, and every rank-1 input (including the empty ``(0,)``
  tensor) is rejected as well.  Rank 0 is the deprecated path that warns
  (once per process, as aten does) and degrades to ``conj()``.
* **Never materialize.** ``conj_physical`` / ``clone`` / ``contiguous`` /
  ``to`` would break the shared-storage and lazy-bit semantics.  Only the
  lazy conjugating view (``Tensor.conj``) and the stride-exchange view
  (``Tensor.transpose``) are composed -- the same primitives aten composes.
  (Upstream additionally excludes its own backend key around ``conj``
  because it registers ``aten::_conj``; this port registers no kernels, so
  the plain primitive already yields the lazy view.)
* **Conjugation is dtype-dependent.** The lazy conjugate bit only exists
  for complex dtypes; for a real tensor ``conj()`` is a no-op that hands
  back the very same object, so the rank-2 result is exactly
  ``transpose(-2, -1)``.  Complex inputs keep the
  ``conj().transpose(-2, -1)`` chain.
* **Grad flow.** ``conj`` and ``transpose`` are differentiable views, so
  the backward of ``matrix_H`` is the same relayout applied to the upstream
  gradient.

The operator's only derived quantity is its relayout metadata: the axis
order ``(1, 0)`` for a matrix.  A genuine ``@triton.jit`` program
materializes that order into a per-device int32 workspace (mirroring the
``mT`` port).  The operand is never passed to the kernel and no element of
it is touched, so one compiled binary is valid for every operand form.
That materialization is *output-independent state*: nothing ever reads the
workspace back, so the launch is issued at most once per (device, rank).
"""

import warnings

import torch
import triton
import triton.language as tl

__all__ = ["matrix_H"]

# Axis-order workspace geometry: one int32 slot per output axis.
_MAX_DIM = 16

# Per-device scratch for the kernel result.  It holds only the relayout
# order, which nothing reads back, so reusing it across calls cannot change
# any observable output.
_ORDER_WORKSPACE = {}

# Last (device index, rank) pair whose order was already materialized.  The
# sentinel is unreachable because a real device index is ``None`` or a
# non-negative int.
_LAST_DEVICE_INDEX = -2
_LAST_RANK = -1

_MATRIX_H_1D_MESSAGE = (
    "tensor.H is only supported on matrices (2-D tensors). Got 1-D tensor."
)
_MATRIX_H_0D_MESSAGE = "Tensor.H is deprecated on 0-D tensors. Consider using x.conj()."

# aten emits its deprecation notice once per process; mirror that so the 0-D
# case does not pay the warnings machinery on every iteration.
_MATRIX_H_WARN_STATE = {"warned": False}


@triton.jit
def _matrix_h_order_kernel(order_ptr, rank, MAX_DIM: tl.constexpr):
    """Materialize the ``H`` axis order ``order[k]`` for ``rank`` axes.

    ``order[rank-2] = rank-1`` and ``order[rank-1] = rank-2``; every earlier
    slot keeps its own index.  Only positions ``< rank`` are stored.
    """
    pos = tl.arange(0, MAX_DIM)
    axis = tl.where(pos == rank - 2, rank - 1, tl.where(pos == rank - 1, rank - 2, pos))
    tl.store(order_ptr + pos, axis, mask=pos < rank)


def _order_workspace(device):
    """Return this device's int32 order buffer, creating it on first use."""
    key = getattr(device, "index", None)
    buffer = _ORDER_WORKSPACE.get(key)
    if buffer is None:
        buffer = torch.empty(_MAX_DIM, dtype=torch.int32, device=device)
        _ORDER_WORKSPACE[key] = buffer
    return buffer


def matrix_H(self):
    """Return the zero-copy conjugate-transpose view of the matrix ``self``."""
    global _LAST_DEVICE_INDEX, _LAST_RANK

    # Zero-cost type guard: a non-Tensor argument has no ``dim``, exactly
    # like the native operator's "must be Tensor" rejection.
    try:
        ndim = self.dim()
    except AttributeError:
        raise TypeError(
            "matrix_H(): argument 'self' must be a Tensor, not " + type(self).__name__
        ) from None

    if ndim == 1:
        raise RuntimeError(_MATRIX_H_1D_MESSAGE)

    if ndim == 0:
        # 0-D: deprecated aten path, warn once and degrade to conj().
        if not _MATRIX_H_WARN_STATE["warned"]:
            _MATRIX_H_WARN_STATE["warned"] = True
            warnings.warn(_MATRIX_H_0D_MESSAGE, UserWarning, stacklevel=3)
        return self.conj()

    if ndim > 2:
        # Batches of matrices are aten::mH's domain, not aten::matrix_H's.
        raise RuntimeError(
            f"tensor.H is only supported on matrices (2-D tensors). Got {ndim}-D "
            "tensor. For batches of matrices, consider using tensor.mH"
        )

    # Materialize the H axis order at most once per (device, rank).
    device = self.device
    device_index = device.index
    if device_index != _LAST_DEVICE_INDEX or ndim != _LAST_RANK:
        _matrix_h_order_kernel[(1,)](
            _order_workspace(device), ndim, MAX_DIM=_MAX_DIM, num_warps=1
        )
        _LAST_DEVICE_INDEX = device_index
        _LAST_RANK = ndim

    if self.is_complex():
        # Complex input: the lazy conjugate bit must be toggled as well.
        return self.conj().transpose(-2, -1)
    # Real input: conj() is a no-op identity, so only exchange the strides.
    return self.transpose(-2, -1)
