from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_FLAT_BLOCK = 1024
_FLAT_BLOCK_LARGE = 2048
_FLAT_LARGE_NUMEL = 1 << 22
_FLAT_WARPS = 4
_STRIDED_BLOCK = 1024
_STRIDED_WARPS = 4
_MAX_RANK = 8


@triton.jit
def _cast_short_flat_kernel(
    x_ptr, o_ptr, numel, FROM_FP8: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    # A scalar `other=0` is materialised as int32 and then cannot be cast to an
    # fp8 pointer element type; a float literal avoids that implicit cast.
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    if FROM_FP8:
        v = x.to(tl.float32).to(tl.int32).to(tl.int16)
    else:
        v = x.to(tl.int32).to(tl.int16)
    tl.store(o_ptr + offs, v, mask=mask)


@triton.jit
def _cast_short_strided_kernel(
    x_ptr,
    o_ptr,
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
    FROM_FP8: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < numel
    if NDIM == 1:
        addr = i * st0
        oaddr = i * ot0
    elif NDIM == 2:
        a = i % sh1
        b = i // sh1
        addr = b * st0 + a * st1
        oaddr = b * ot0 + a * ot1
    elif NDIM == 3:
        a = i % sh2
        r = i // sh2
        b = r % sh1
        c = r // sh1
        addr = c * st0 + b * st1 + a * st2
        oaddr = c * ot0 + b * ot1 + a * ot2
    elif NDIM == 4:
        a = i % sh3
        r = i // sh3
        b = r % sh2
        r = r // sh2
        c = r % sh1
        d = r // sh1
        addr = d * st0 + c * st1 + b * st2 + a * st3
        oaddr = d * ot0 + c * ot1 + b * ot2 + a * ot3
    elif NDIM == 5:
        a = i % sh4
        r = i // sh4
        b = r % sh3
        r = r // sh3
        c = r % sh2
        r = r // sh2
        d = r % sh1
        e = r // sh1
        addr = e * st0 + d * st1 + c * st2 + b * st3 + a * st4
        oaddr = e * ot0 + d * ot1 + c * ot2 + b * ot3 + a * ot4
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
        addr = f * st0 + e * st1 + d * st2 + c * st3 + b * st4 + a * st5
        oaddr = f * ot0 + e * ot1 + d * ot2 + c * ot3 + b * ot4 + a * ot5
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
        addr = g * st0 + f * st1 + e * st2 + d * st3 + c * st4 + b * st5 + a * st6
        oaddr = g * ot0 + f * ot1 + e * ot2 + d * ot3 + c * ot4 + b * ot5 + a * ot6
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
        addr = (
            h * st0
            + g * st1
            + f * st2
            + e * st3
            + d * st4
            + c * st5
            + b * st6
            + a * st7
        )
        oaddr = (
            h * ot0
            + g * ot1
            + f * ot2
            + e * ot3
            + d * ot4
            + c * ot5
            + b * ot6
            + a * ot7
        )
    x = tl.load(x_ptr + addr, mask=mask, other=0.0)
    if FROM_FP8:
        v = x.to(tl.float32).to(tl.int32).to(tl.int16)
    else:
        v = x.to(tl.int32).to(tl.int16)
    tl.store(o_ptr + oaddr, v, mask=mask)


_FP8_DTYPES = tuple(
    d
    for d in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
    )
    if d is not None
)


def cast_Short(self, non_blocking=False):
    """Cast to int16 (aten::_cast_Short); int16 input returns self, complex keeps the real part.

    Contract mirrored from the Gems pytest suite (tests/test__cast_Short.py):
      * if ``self`` is already int16 the native op returns the very same object
        (``op(x) is x``) for contiguous/slice/transpose/offset/expanded views,
        0-dim and empty tensors -> identity return, no allocation, no launch.
      * otherwise: out[i] = cast to int16 of the element at the storage address
        decoded from the flat output index using self.shape/stride.
      * complex64 input keeps only its real part (zero-copy ``.real`` view).
      * conversion chain ``x.to(tl.int32).to(tl.int16)`` matches ATen including
        int16 boundary wraparound; float8 goes through float32 first.
    """
    logger.debug("GEMS CAST_SHORT")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Short(): argument 'self' must be a Tensor, not "
            + type(self).__name__
        )
    if not isinstance(non_blocking, (bool, int, float)):
        raise TypeError(
            "_cast_Short(): argument 'non_blocking' must be a bool, not "
            + type(non_blocking).__name__
        )

    # Same-dtype contract: the native operator returns the input object itself.
    if self.dtype == torch.int16:
        return self

    src = self
    if src.is_complex():
        # Casting complex -> real keeps the real part; .real is a zero-copy view
        # with doubled strides (and it materialises the lazy conjugate bit).
        src = src.real

    out = torch.empty_like(self, dtype=torch.int16)
    numel = src.numel()
    if numel == 0:
        return out

    from_fp8 = src.dtype in _FP8_DTYPES

    if src.is_contiguous():
        # Larger tiles only help the truly large, small-element shapes.
        if numel >= _FLAT_LARGE_NUMEL and src.dtype.itemsize <= 2:
            block = _FLAT_BLOCK_LARGE
        else:
            block = _FLAT_BLOCK
        grid = ((numel + block - 1) // block,)
        _cast_short_flat_kernel[grid](
            src, out, numel, FROM_FP8=from_fp8, BLOCK=block, num_warps=_FLAT_WARPS
        )
        return out

    ndim = src.dim()
    if ndim > _MAX_RANK:
        raise NotImplementedError("_cast_Short: rank %d is not supported" % ndim)
    pad = _MAX_RANK - ndim
    sh = list(src.shape) + [1] * pad
    st = list(src.stride()) + [0] * pad
    ot = list(out.stride()) + [0] * pad
    grid = ((numel + _STRIDED_BLOCK - 1) // _STRIDED_BLOCK,)
    _cast_short_strided_kernel[grid](
        src,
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
        FROM_FP8=from_fp8,
        BLOCK=_STRIDED_BLOCK,
        num_warps=_STRIDED_WARPS,
    )
    return out


def bench_cast_Short(scale):
    torch.manual_seed(99)
    dtype = torch.int32
    if dtype is torch.bool:
        x = (torch.arange(2 * 17) % 3 == 0).reshape(2, 17)
    elif dtype.is_floating_point:
        x = torch.randn(2 * 17, dtype=dtype).reshape(2, 17) * 100
    else:
        info = torch.iinfo(dtype)
        lo = max(info.min, -70000)
        hi = min(info.max, 70001)
        x = torch.randint(lo, hi, (2 * scale, 17), dtype=dtype)
    return benchmark.compare_providers(
        f"cast_Short(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._cast_Short(x),
            "triton-riscv": lambda: cast_Short(x),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [25962706, 33232263, 42319210]:
        bench_cast_Short(scale)
