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
def _cast_half_value(x):
    # aten converts every source through float32 (Half's constructor takes a
    # float): float64 rounds through float32 first -- observably different
    # from a direct 64->16 cast near fp16 rounding ties -- and bfloat16 and
    # the integer sources take the same float detour.  Only an already-float32
    # source narrows straight down to float16.
    if x.dtype != tl.float32:
        x = x.to(tl.float32)
    return x.to(tl.float16)


@triton.jit
def _cast_half_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, _cast_half_value(x), offsets < N)


@triton.jit
def _cast_half_strided(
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
    tl.store(Y + dst, _cast_half_value(x), offsets < N)


def cast_Half(self, non_blocking=False):
    """Cast to float16 (aten::_cast_Half); float16 input returns self.

    Semantics reproduced from the native operator:

    * ``self.dtype == torch.float16`` -> the native cast is a zero-copy
      identity that returns the very same tensor object.
    * every element is converted with aten's round-to-nearest-even chain
      (every source dtype goes through float32, so a float64 input is
      double-rounded exactly like the native ``Half(float)`` constructor)
      and out-of-range magnitudes become +/-Inf, subnormals included;
    * complex sources keep only the real component (aten discards the
      imaginary part; ``.real`` is a zero-copy view with doubled strides);
    * an empty source returns an allocated empty float16 tensor without a
      launch.

    The upstream CPU-device fallback branch is dropped so CPU inputs also run
    the Triton kernels (values identical to aten on every dtype handled
    here); sparse/quantized/neg-bit/grad-requiring inputs redispatch to aten.
    """
    logger.debug("GEMS CAST_HALF")
    if self.dtype == torch.float16:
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
            _FALLBACK_KEYSET, self, dtype=torch.float16, non_blocking=non_blocking
        )
    # Complex -> real part: aten discards the imaginary component and .real
    # is a zero-copy view with doubled strides that the strided kernel
    # decodes.
    src = self.real if self.is_complex() else self
    out = torch.empty_like(self, dtype=torch.float16)
    n = src.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, 1024),)
    if src.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(src):
        # A linear storage-to-storage copy is exact for any dense permutation
        # (empty_like preserves the strides of a dense non-overlapping input).
        _cast_half_kernel[grid](src, out, n, BLOCK=1024)
    else:
        order = sorted(range(src.ndim), key=lambda dim: out.stride(dim), reverse=True)
        shape = tuple(src.shape[dim] for dim in order)
        strides = tuple(src.stride(dim) for dim in order)
        out_strides = tuple(out.stride(dim) for dim in order)
        _cast_half_strided[grid](src, out, n, shape, strides, out_strides, BLOCK=1024)
    return out


def bench_cast_Half(scale):
    torch.manual_seed(99)
    xt = torch.randn(4 * scale, 6).t()
    return benchmark.compare_providers(
        f"cast_Half(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._cast_Half(xt),
            "triton-riscv": lambda: cast_Half(xt),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [33094941, 42361524, 53944753]:
        bench_cast_Half(scale)
