from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)

# Rank specialization bound for the stride-aware path.
_MAX_RANK = 8

_FLAT_BLOCK = 1024
_FLAT_WARPS = 4
_STRIDED_BLOCK = 512
_STRIDED_WARPS = 4

_INT32_LIMIT = 0x7FFFFFFF


@triton.jit
def _cast_long_flat_kernel(
    x_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    SAFE_LOAD: tl.constexpr,
    WIDE: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        # numel is an exact multiple of BLOCK: no predication at all.
        v = tl.load(x_ptr + offs, eviction_policy="evict_first")
    else:
        mask = offs < numel
        if SAFE_LOAD:
            # float8 element types reject an integer ``other``; clamp instead.
            v = tl.load(x_ptr + tl.where(mask, offs, 0), eviction_policy="evict_first")
        else:
            v = tl.load(x_ptr + offs, mask=mask, other=0, eviction_policy="evict_first")
    if MODE == 1:
        r = v.to(tl.float32).to(tl.int64)
    else:
        r = v.to(tl.int64)
    if EVEN:
        tl.store(out_ptr + offs, r)
    else:
        tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _cast_long_strided_kernel(
    x_ptr,
    out_ptr,
    numel,
    sh0,
    sh1,
    sh2,
    sh3,
    sh4,
    sh5,
    sh6,
    sh7,
    st0,
    st1,
    st2,
    st3,
    st4,
    st5,
    st6,
    st7,
    ot0,
    ot1,
    ot2,
    ot3,
    ot4,
    ot5,
    ot6,
    ot7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    SAFE_LOAD: tl.constexpr,
    WIDE: tl.constexpr,
):
    """Elementwise cast over a strided view.

    The logical linear index is decomposed into a multi-index over the shape
    (dims with extent 1 contribute nothing, so padded dims are free). The input
    address is rebuilt from the original strides and the output address from the
    strides ``empty_like`` allocated, so a non-contiguous input keeps its layout.
    A stride of 0 is a broadcast alias and simply reads the same element again.
    """
    pid = tl.program_id(0)
    if WIDE:
        i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < numel

    if NDIM == 1:
        src = i * st0
        dst = i * ot0
    elif NDIM == 2:
        a = i % sh1
        r = i // sh1
        src = a * st1 + r * st0
        dst = a * ot1 + r * ot0
    elif NDIM == 3:
        a = i % sh2
        r = i // sh2
        b = r % sh1
        c = r // sh1
        src = a * st2 + b * st1 + c * st0
        dst = a * ot2 + b * ot1 + c * ot0
    elif NDIM == 4:
        a = i % sh3
        r = i // sh3
        b = r % sh2
        r = r // sh2
        c = r % sh1
        d = r // sh1
        src = a * st3 + b * st2 + c * st1 + d * st0
        dst = a * ot3 + b * ot2 + c * ot1 + d * ot0
    elif NDIM == 5:
        a = i % sh4
        r = i // sh4
        b = r % sh3
        r = r // sh3
        c = r % sh2
        r = r // sh2
        d = r % sh1
        e = r // sh1
        src = a * st4 + b * st3 + c * st2 + d * st1 + e * st0
        dst = a * ot4 + b * ot3 + c * ot2 + d * ot1 + e * ot0
    elif NDIM == 6:
        a = i % sh5
        r = i // sh5
        b = r % sh4
        r = r // sh4
        c = r % sh3
        r = r // sh3
        d = r % sh2
        r = r // sh2
        e = r % sh1
        f = r // sh1
        src = a * st5 + b * st4 + c * st3 + d * st2 + e * st1 + f * st0
        dst = a * ot5 + b * ot4 + c * ot3 + d * ot2 + e * ot1 + f * ot0
    elif NDIM == 7:
        a = i % sh6
        r = i // sh6
        b = r % sh5
        r = r // sh5
        c = r % sh4
        r = r // sh4
        d = r % sh3
        r = r // sh3
        e = r % sh2
        r = r // sh2
        f = r % sh1
        g = r // sh1
        src = a * st6 + b * st5 + c * st4 + d * st3 + e * st2 + f * st1 + g * st0
        dst = a * ot6 + b * ot5 + c * ot4 + d * ot3 + e * ot2 + f * ot1 + g * ot0
    else:
        a = i % sh7
        r = i // sh7
        b = r % sh6
        r = r // sh6
        c = r % sh5
        r = r // sh5
        d = r % sh4
        r = r // sh4
        e = r % sh3
        r = r // sh3
        f = r % sh2
        r = r // sh2
        g = r % sh1
        h = r // sh1
        src = (
            a * st7
            + b * st6
            + c * st5
            + d * st4
            + e * st3
            + f * st2
            + g * st1
            + h * st0
        )
        dst = (
            a * ot7
            + b * ot6
            + c * ot5
            + d * ot4
            + e * ot3
            + f * ot2
            + g * ot1
            + h * ot0
        )

    if SAFE_LOAD:
        v = tl.load(x_ptr + tl.where(mask, src, 0), eviction_policy="evict_first")
    else:
        v = tl.load(x_ptr + src, mask=mask, other=0, eviction_policy="evict_first")
    if MODE == 1:
        r_out = v.to(tl.float32).to(tl.int64)
    else:
        r_out = v.to(tl.int64)
    tl.store(out_ptr + dst, r_out, mask=mask)


def cast_Long(self, non_blocking=False):
    """Cast to int64 (aten::_cast_Long): floats truncate toward zero; int64 input returns self.

    Semantics reproduced from the native operator (ported from upstream FlagGems):

    * ``self.dtype == torch.int64`` -> the native cast is a zero-copy identity that
      returns the very same tensor object, so no kernel and no copy is produced.
    * every other dtype is read out of place and converted elementwise to int64:
        - signed integers / bool: width extension to int64,
        - float64: direct truncating conversion (fptosi, i.e. round toward zero),
        - float32 / float16 / bfloat16 / float8: widened to float32 and then
          truncated toward zero.
    * ``non_blocking`` is accepted positionally or by keyword, must be a bool, and is
      a no-op for a same-device cast.
    """
    logger.debug("GEMS CAST_LONG")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Long() received an invalid combination of arguments - got %r, "
            "but expected Tensor self" % type(self).__name__
        )
    if not isinstance(non_blocking, bool):
        raise TypeError(
            "non_blocking must be a bool, got %r" % type(non_blocking).__name__
        )

    # Zero-copy identity alias for an already-int64 operand.
    if self.dtype == torch.int64:
        return self

    # empty_like mirrors the layout (shape + strides) the native cast allocates,
    # so a non-contiguous input yields an equally non-contiguous output.
    out = torch.empty_like(self, dtype=torch.int64)
    numel = self.numel()
    if numel == 0:
        return out

    dtype = self.dtype
    if dtype in _FP8_DTYPES:
        mode = 1
        safe_load = True
    elif dtype.is_floating_point:
        mode = 0 if dtype == torch.float64 else 1
        safe_load = False
    else:
        mode = 0
        safe_load = False
    wide = numel > _INT32_LIMIT

    if self.is_contiguous():
        grid = (triton.cdiv(numel, _FLAT_BLOCK),)
        _cast_long_flat_kernel[grid](
            self,
            out,
            numel,
            BLOCK=_FLAT_BLOCK,
            MODE=mode,
            SAFE_LOAD=safe_load,
            WIDE=wide,
            EVEN=(numel % _FLAT_BLOCK) == 0,
            num_warps=_FLAT_WARPS,
        )
        return out

    shape = list(self.shape)
    stride = list(self.stride())
    out_stride = list(out.stride())
    ndim = len(shape)
    if ndim > _MAX_RANK:
        raise NotImplementedError("unsupported rank for _cast_Long")
    sh = shape + [1] * (_MAX_RANK - ndim)
    st = stride + [0] * (_MAX_RANK - ndim)
    ot = out_stride + [0] * (_MAX_RANK - ndim)
    grid = (triton.cdiv(numel, _STRIDED_BLOCK),)
    _cast_long_strided_kernel[grid](
        self,
        out,
        numel,
        sh[0],
        sh[1],
        sh[2],
        sh[3],
        sh[4],
        sh[5],
        sh[6],
        sh[7],
        st[0],
        st[1],
        st[2],
        st[3],
        st[4],
        st[5],
        st[6],
        st[7],
        ot[0],
        ot[1],
        ot[2],
        ot[3],
        ot[4],
        ot[5],
        ot[6],
        ot[7],
        NDIM=ndim,
        BLOCK=_STRIDED_BLOCK,
        MODE=mode,
        SAFE_LOAD=safe_load,
        WIDE=wide,
        num_warps=_STRIDED_WARPS,
    )
    return out


def bench_cast_Long(scale):
    torch.manual_seed(99)
    dtype = torch.int32
    if dtype is torch.bool:
        x = (torch.arange(2 * 17) % 3 == 0).reshape(2, 17)
    elif dtype.is_floating_point:
        x = torch.randn(2 * 17, dtype=dtype).reshape(2, 17) * 1000.0
    else:
        info = torch.iinfo(dtype)
        lo = max(info.min, -70000)
        hi = min(info.max, 70001)
        x = torch.randint(lo, hi, (2 * scale, 17), dtype=dtype)
    return benchmark.compare_providers(
        f"cast_Long(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._cast_Long(x),
            "triton-riscv": lambda: cast_Long(x),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [6673226, 8541729, 10877358]:
        bench_cast_Long(scale)
