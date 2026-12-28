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


@triton.jit
def _pad_enum_kernel(
    x_ptr,
    out_ptr,
    numel_out,
    value,
    in_shape: tl.constexpr,
    out_shape: tl.constexpr,
    out_stride: tl.constexpr,
    in_stride: tl.constexpr,
    pad_left: tl.constexpr,
    NDIM: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel_out
    o = offs  # output linear index

    in_offset = tl.zeros((BLOCK,), dtype=tl.int32)
    oob = tl.zeros((BLOCK,), dtype=tl.int1)

    for d in tl.static_range(NDIM):
        c = (o // out_stride[d]) % out_shape[d]  # output coordinate along dim d
        j = c - pad_left[d]  # position relative to input start

        if MODE == 3:  # constant
            dim_oob = (j < 0) | (j >= in_shape[d])
            oob = oob | dim_oob
            in_coord = tl.where(dim_oob, 0, j)
        elif MODE == 1:  # replicate
            in_coord = tl.maximum(0, tl.minimum(j, in_shape[d] - 1))
        elif MODE == 2:  # circular
            r = j % in_shape[d]
            in_coord = tl.where(r < 0, r + in_shape[d], r)
        else:  # MODE == 0, reflect (reflect_101)
            if in_shape[d] == 1:
                in_coord = tl.zeros((BLOCK,), dtype=tl.int32)
            else:
                m = j % (2 * (in_shape[d] - 1))
                m = tl.where(m < 0, m + 2 * (in_shape[d] - 1), m)
                in_coord = tl.where(m >= in_shape[d], 2 * (in_shape[d] - 1) - m, m)

        in_offset += in_coord * in_stride[d]

    load_mask = mask & (~oob)
    x_val = tl.load(x_ptr + in_offset, mask=load_mask, other=0.0)
    val = tl.full((BLOCK,), value, dtype=x_val.dtype)
    result = tl.where(oob, val, x_val)
    tl.store(out_ptr + offs, result, mask=mask)


# aten padding_mode enum -> readable name (matches torch._C._nn._pad_enum:
# 0 = reflect, 1 = replicate, 2 = circular, 3 = constant).
_MODE_REFLECT = 0
_MODE_REPLICATE = 1
_MODE_CIRCULAR = 2
_MODE_CONSTANT = 3


def _pad_enum(self, pad, mode, value=None):
    """F.pad core (aten::_pad_enum): one gather kernel for reflect/replicate/circular/constant.

    ``mode`` follows torch._C._nn._pad_enum's numbering (0 reflect, 1 replicate,
    2 circular, 3 constant); the padding sequence is aten-ordered (last dim
    first). Unlike aten -- which dispatches only (len(pad), dim) combinations
    (2, 2D/3D), (4, 3D/4D), (6, 4D/5D) -- this kernel handles any
    ``len(pad)/2 <= dim`` combination directly (upstream behavior kept).
    """
    logger.debug("GEMS _PAD_ENUM")

    assert len(pad) % 2 == 0, "Padding length must be divisible by 2"
    ndim = self.dim()
    k = len(pad) // 2
    assert k <= ndim, "Padding length too large"

    inp = self.contiguous()
    in_shape = list(inp.shape)
    out_shape = list(in_shape)
    pad_left = [0] * ndim
    for i in range(k):
        dim = ndim - 1 - i
        left = pad[2 * i]
        right = pad[2 * i + 1]
        out_shape[dim] = in_shape[dim] + left + right
        pad_left[dim] = left

    if mode == _MODE_REFLECT:
        for i in range(k):
            dim = ndim - 1 - i
            assert pad[2 * i] < in_shape[dim] and pad[2 * i + 1] < in_shape[dim], (
                "Padding size should be less than the corresponding input dimension"
            )
    elif mode == _MODE_CIRCULAR:
        for i in range(k):
            dim = ndim - 1 - i
            assert pad[2 * i] <= in_shape[dim] and pad[2 * i + 1] <= in_shape[dim], (
                "Padding value causes wrapping around more than once"
            )

    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    numel_out = out.numel()
    v = float(value) if (mode == _MODE_CONSTANT and value is not None) else 0.0

    if numel_out == 0:
        return out

    # BLOCK sizes tuned per rank on NVIDIA H20-3e (KernelGen sweep).
    if ndim <= 1:
        # 1D inputs are tiny: a small tile avoids wasted launch overhead.
        BLOCK = 512
    elif ndim == 2:
        # 2D gathers do little per-element index math, so a large tile wins.
        BLOCK = 2048
    else:
        # Higher-rank gathers do more index math per element; 1024 balances it.
        BLOCK = 1024
    grid = (triton.cdiv(numel_out, BLOCK),)

    _pad_enum_kernel[grid](
        inp,
        out,
        numel_out,
        v,
        in_shape=tuple(in_shape),
        out_shape=tuple(out_shape),
        out_stride=tuple(out.stride()),
        in_stride=tuple(inp.stride()),
        pad_left=tuple(pad_left),
        NDIM=ndim,
        MODE=int(mode),
        BLOCK=BLOCK,
    )
    return out


def bench__pad_enum(rows):
    torch.manual_seed(99)
    x = torch.randn(rows, 32, 128)
    return benchmark.compare_providers(
        f"_pad_enum(rows={rows})",
        {
            "torch": lambda: F.pad(x, (1, 2), mode="reflect"),
            "triton-riscv": lambda: _pad_enum(x, (1, 2), 0),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [
        122880,
        83886,
        106823,
    ]:
        bench__pad_enum(rows)
