from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import torch.nn.functional as F

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@triton.jit
def _cast_char_value(x):
    # Match CUDA's float-to-int32 conversion before narrowing to signed int8.
    if x.dtype.is_floating():
        if x.dtype == tl.float16 or x.dtype == tl.bfloat16:
            x = x.to(tl.float32)
        x = x.to(tl.int32)
    return x.to(tl.int8)


@triton.jit
def _cast_char_strided(
    X, Y, N, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    remaining = offsets
    src = tl.full((BLOCK,), 0, tl.int64)
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        src += (remaining % SHAPE[dim]) * STRIDES[dim]
        remaining //= SHAPE[dim]
    x = tl.load(X + src, offsets < N, other=0)
    tl.store(Y + offsets, _cast_char_value(x), offsets < N)


@triton.jit
def _cast_char_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, _cast_char_value(x), offsets < N)


def cast_Char(self, non_blocking=False):
    """Cast to int8 (aten::_cast_Char): floats narrow through int32 with wraparound.

    The upstream CPU-device fallback branch is dropped so CPU inputs also run
    the Triton kernels (values identical to aten on every dtype handled here).
    """
    logger.debug("GEMS CAST_CHAR")
    if self.dtype == torch.int8:
        return self
    if (
        self.layout != torch.strided
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or self.dtype
        not in (
            torch.bool,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        )
    ):
        return torch.ops.aten._to_copy.default.redispatch(
            _FALLBACK_KEYSET, self, dtype=torch.int8, non_blocking=non_blocking
        )
    out = torch.empty_like(self, dtype=torch.int8)
    n = self.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, 1024),)
    if self.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(self):
        _cast_char_kernel[grid](self, out, n, BLOCK=1024)
    else:
        order = sorted(range(self.ndim), key=lambda dim: out.stride(dim), reverse=True)
        shape = tuple(self.shape[dim] for dim in order)
        strides = tuple(self.stride(dim) for dim in order)
        _cast_char_strided[grid](self, out, n, shape, strides, BLOCK=1024)
    return out


def bench_cast_Char(rows):
    torch.manual_seed(99)
    x=torch.randn(rows,256,dtype=torch.float64).T
    return benchmark.compare_providers(
        f"cast_Char(rows={rows})",
        {
            "torch": lambda: torch.ops.aten._cast_Char(x),
            "triton-riscv": lambda: cast_Char(x),
        },
        rtol=0.0002, atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [4686510, 6092463, 7732741]:
        bench_cast_Char(rows)
