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
def _cast_double_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0)
    tl.store(Y + offsets, x.to(tl.float64), offsets < N)


@triton.jit
def _cast_double_strided(
    X, Y, N, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    remaining = offsets
    src = tl.full((BLOCK,), 0, tl.int64)
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        src += (remaining % SHAPE[dim]) * STRIDES[dim]
        remaining //= SHAPE[dim]
    x = tl.load(X + src, offsets < N, other=0)
    tl.store(Y + offsets, x.to(tl.float64), offsets < N)


def cast_Double(self, non_blocking=False):
    """Cast to float64 (aten::_cast_Double) via Triton elementwise/wide loads.

    The upstream CPU-device fallback branch is dropped so CPU inputs also run
    the Triton kernels (values identical to aten on every dtype handled here).
    """
    logger.debug("GEMS CAST_DOUBLE")
    if self.dtype == torch.float64:
        return self
    if (
        self.layout != torch.strided
        or self.is_complex()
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
        )
    ):
        return torch.ops.aten._to_copy.default.redispatch(
            _FALLBACK_KEYSET, self, dtype=torch.float64, non_blocking=non_blocking
        )
    out = torch.empty_like(self, dtype=torch.float64)
    n = self.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, 1024),)
    if self.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(self):
        _cast_double_kernel[grid](self, out, n, BLOCK=1024)
    else:
        order = sorted(range(self.ndim), key=lambda dim: out.stride(dim), reverse=True)
        shape = tuple(self.shape[dim] for dim in order)
        strides = tuple(self.stride(dim) for dim in order)
        _cast_double_strided[grid](self, out, n, shape, strides, BLOCK=1024)
    return out


def bench_cast_Double(scale):
    torch.manual_seed(99)
    dtype = torch.int32
    if dtype is torch.bool:
        x = (torch.arange(2 * 17) % 3 == 0).reshape(2, 17)
    elif dtype.is_floating_point:
        x = torch.randn(2 * 17, dtype=dtype).reshape(2, 17)
    else:
        info = torch.iinfo(dtype)
        lo = max(info.min, -70000)
        hi = min(info.max, 70001)
        x = torch.randint(lo, hi, (2 * scale, 17), dtype=dtype)
    return benchmark.compare_providers(
        f"cast_Double(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._cast_Double(x),
            "triton-riscv": lambda: cast_Double(x),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [6734185, 8619756, 10976721]:
        bench_cast_Double(scale)
