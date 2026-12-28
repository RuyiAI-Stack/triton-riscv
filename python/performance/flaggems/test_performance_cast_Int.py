from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@triton.jit
def _cast_int_value(x):
    # aten's static_cast chain: float64 truncates directly toward zero, the
    # other floats (float16/bfloat16/float32) convert through float32 first,
    # and the integer sources (int64 included) narrow with wraparound; bool
    # maps to 0/1.
    if x.dtype == tl.float64:
        return x.to(tl.int32)
    if x.dtype.is_floating():
        return x.to(tl.float32).to(tl.int32)
    return x.to(tl.int32)


@triton.jit
def _cast_int_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, _cast_int_value(x), offsets < N)


@triton.jit
def _cast_int_strided(
    X,
    Y,
    N,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Unravel the flat index into a multi-index over SHAPE (ordered so the
    # output's fastest dim is last) and rebuild both addresses: the source
    # from the input strides (a .real view has doubled strides) and the
    # destination from the strides empty_like allocated.
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    remaining = offsets
    src = tl.full((BLOCK,), 0, tl.int64)
    dst = tl.full((BLOCK,), 0, tl.int64)
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        idx = remaining % SHAPE[dim]
        src += idx * STRIDES[dim]
        dst += idx * OUT_STRIDES[dim]
        remaining //= SHAPE[dim]
    x = tl.load(X + src, offsets < N, other=0)
    tl.store(Y + dst, _cast_int_value(x), offsets < N)


def cast_Int(self, non_blocking=False):
    """Cast to int32 (aten::_cast_Int); int32 input returns self.

    Semantics reproduced from the native operator:

    * ``self.dtype == torch.int32`` -> the native cast is a zero-copy
      identity that returns the very same tensor object.
    * every other strided dtype is read out of place and converted
      elementwise: floating inputs truncate toward zero (float64 directly,
      the narrower floats through float32 first), ``int64`` narrows with
      wraparound, and ``bool`` maps to 0/1;
    * complex sources keep only the real component (aten discards the
      imaginary part; ``.real`` is a zero-copy view with doubled strides);
    * sparse COO inputs keep their indices (nnz and duplicates included) and
      only the stored values are cast, via the aten redispatch;
    * an empty source returns an allocated empty int32 tensor without a
      launch.

    The upstream CPU-device fallback branch is dropped so CPU inputs also run
    the Triton kernels (values identical to aten on every dtype handled
    here); sparse/quantized/neg-bit/grad-requiring inputs redispatch to aten.
    """
    logger.debug("GEMS CAST_INT")
    if self.dtype == torch.int32:
        return self
    if (
        self.layout != torch.strided
        or self.is_quantized
        or self.is_neg()
        or (self.requires_grad and torch.is_grad_enabled())
        or self.dtype
        not in (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        )
    ):
        return torch.ops.aten._to_copy.default.redispatch(
            _FALLBACK_KEYSET, self, dtype=torch.int32, non_blocking=non_blocking
        )
    # Complex -> real part: aten discards the imaginary component and .real
    # is a zero-copy view with doubled strides that the strided kernel
    # decodes.
    src = self.real if self.is_complex() else self
    out = torch.empty_like(self, dtype=torch.int32)
    n = src.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, 1024),)
    if src.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(src):
        # A linear storage-to-storage copy is exact for any dense permutation
        # (empty_like preserves the strides of a dense non-overlapping input).
        _cast_int_kernel[grid](src, out, n, BLOCK=1024)
    else:
        order = sorted(range(src.ndim), key=lambda dim: out.stride(dim), reverse=True)
        shape = tuple(src.shape[dim] for dim in order)
        strides = tuple(src.stride(dim) for dim in order)
        out_strides = tuple(out.stride(dim) for dim in order)
        _cast_int_strided[grid](src, out, n, shape, strides, out_strides, BLOCK=1024)
    return out


def bench_cast_Int(scale):
    torch.manual_seed(99)
    xt = torch.randn(4 * scale, 6).t()
    return benchmark.compare_providers(
        f"cast_Int(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._cast_Int(xt),
            "triton-riscv": lambda: cast_Int(xt),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [
        26250112,
        21474836,
        32816236,
    ]:
        bench_cast_Int(scale)
