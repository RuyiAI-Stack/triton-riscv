"""CPU benchmark extracted from python/examples/flaggems/scatter_reduce.py."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _pad5(lst, fill):
    """Pad a list to exactly 5 elements from the left with `fill`.

    This enables uniform 5D coordinate decoding in kernels regardless
    of the actual tensor dimensionality (1D-5D). Shapes are padded with 1,
    strides with 0.
    """
    return [fill] * (5 - len(lst)) + lst if len(lst) < 5 else lst


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_sum_2d_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    mask_ptr,
    N,
    src_ncols,
    out_ncols,
    DIM: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        row = offsets // src_ncols
        col = offsets % src_ncols

        if DIM == 0:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = idx * out_ncols + col
        else:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = row * out_ncols + idx

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)
        tl.atomic_add(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")

        if USE_MASK:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_prod_2d_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    mask_ptr,
    N,
    src_ncols,
    out_ncols,
    DIM: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        row = offsets // src_ncols
        col = offsets % src_ncols

        if DIM == 0:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = idx * out_ncols + col
        else:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = row * out_ncols + idx

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)

        # CAS loop for product
        stop = tl.where(mask, 0, 1).to(tl.int1)
        block_stop = False
        while not block_stop:
            cur_val = tl.load(out_ptr + out_offsets, mask=mask, other=0.0)
            new_val = tl.where(stop, cur_val, cur_val * src_val)
            cas_res = tl.atomic_cas(
                out_ptr + out_offsets, cur_val, new_val, sem="relaxed"
            )
            stop |= cur_val.to(tl.int32, bitcast=True) == cas_res.to(
                tl.int32, bitcast=True
            )
            block_stop = tl.sum(stop.to(tl.int32)) == BLOCK

        if USE_MASK:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_mean_2d_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    count_ptr,
    mask_ptr,
    N,
    src_ncols,
    out_ncols,
    DIM: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        row = offsets // src_ncols
        col = offsets % src_ncols

        if DIM == 0:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = idx * out_ncols + col
        else:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = row * out_ncols + idx

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)

        tl.atomic_add(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")
        ones_f = tl.full((BLOCK,), 1.0, dtype=tl.float32)
        tl.atomic_add(count_ptr + out_offsets, ones_f, mask=mask, sem="relaxed")

        if USE_MASK:
            ones_i = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones_i, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_amax_2d_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    mask_ptr,
    N,
    src_ncols,
    out_ncols,
    DIM: tl.constexpr,
    IS_AMAX: tl.constexpr,
    USE_MASK: tl.constexpr,
    USE_CAS: tl.constexpr,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        row = offsets // src_ncols
        col = offsets % src_ncols

        if DIM == 0:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = idx * out_ncols + col
        else:
            src_offsets = row * src_ncols + col
            idx = tl.load(index_ptr + src_offsets, mask=mask, other=0).to(tl.int64)
            out_offsets = row * out_ncols + idx

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)

        if USE_CAS:
            stop = tl.where(mask, 0, 1).to(tl.int1)
            block_stop = False
            while not block_stop:
                cur_val = tl.load(out_ptr + out_offsets, mask=mask, other=0.0)
                cur_bits = cur_val.to(tl.int32, bitcast=True)
                src_bits = src_val.to(tl.int32, bitcast=True)
                if IS_AMAX:
                    ordered_bits = tl.where(src_val > cur_val, src_bits, cur_bits)
                else:
                    ordered_bits = tl.where(src_val < cur_val, src_bits, cur_bits)
                new_bits = tl.where(src_val != src_val, src_bits, ordered_bits)
                new_bits = tl.where(cur_val != cur_val, cur_bits, new_bits)
                new_bits = tl.where(stop, cur_bits, new_bits)
                new_val = new_bits.to(tl.float32, bitcast=True)
                cas_res = tl.atomic_cas(
                    out_ptr + out_offsets, cur_val, new_val, sem="relaxed"
                )
                stop |= cur_bits == cas_res.to(tl.int32, bitcast=True)
                block_stop = tl.sum(stop.to(tl.int32)) == BLOCK
        else:
            if IS_AMAX:
                tl.atomic_max(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")
            else:
                tl.atomic_min(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")

        if USE_MASK:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_sum_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    mask_ptr,
    N,
    out_stride_dim,
    src_stride_dim,
    src_shape_dim,
    out_shape_dim,
    DIM: tl.constexpr,
    USE_MASK: tl.constexpr,
    src_stride_0,
    src_stride_1,
    src_stride_2,
    src_stride_3,
    src_stride_4,
    src_shape_0,
    src_shape_1,
    src_shape_2,
    src_shape_3,
    src_shape_4,
    idx_stride_0,
    idx_stride_1,
    idx_stride_2,
    idx_stride_3,
    idx_stride_4,
    out_stride_0,
    out_stride_1,
    out_stride_2,
    out_stride_3,
    out_stride_4,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        remaining = offsets
        coord0 = remaining // (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        coord1 = remaining // (src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_2 * src_shape_3 * src_shape_4)
        coord2 = remaining // (src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_3 * src_shape_4)
        coord3 = remaining // src_shape_4
        coord4 = remaining % src_shape_4

        idx_offsets = (
            coord0 * idx_stride_0
            + coord1 * idx_stride_1
            + coord2 * idx_stride_2
            + coord3 * idx_stride_3
            + coord4 * idx_stride_4
        )
        src_offsets = (
            coord0 * src_stride_0
            + coord1 * src_stride_1
            + coord2 * src_stride_2
            + coord3 * src_stride_3
            + coord4 * src_stride_4
        )

        idx = tl.load(index_ptr + idx_offsets, mask=mask, other=0).to(tl.int64)

        if DIM == 0:
            out_offsets = (
                idx * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 1:
            out_offsets = (
                coord0 * out_stride_0
                + idx * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 2:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + idx * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 3:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + idx * out_stride_3
                + coord4 * out_stride_4
            )
        else:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + idx * out_stride_4
            )

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)
        tl.atomic_add(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")

        if USE_MASK:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_prod_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    mask_ptr,
    N,
    out_stride_dim,
    src_stride_dim,
    src_shape_dim,
    out_shape_dim,
    DIM: tl.constexpr,
    USE_MASK: tl.constexpr,
    src_stride_0,
    src_stride_1,
    src_stride_2,
    src_stride_3,
    src_stride_4,
    src_shape_0,
    src_shape_1,
    src_shape_2,
    src_shape_3,
    src_shape_4,
    idx_stride_0,
    idx_stride_1,
    idx_stride_2,
    idx_stride_3,
    idx_stride_4,
    out_stride_0,
    out_stride_1,
    out_stride_2,
    out_stride_3,
    out_stride_4,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        remaining = offsets
        coord0 = remaining // (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        coord1 = remaining // (src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_2 * src_shape_3 * src_shape_4)
        coord2 = remaining // (src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_3 * src_shape_4)
        coord3 = remaining // src_shape_4
        coord4 = remaining % src_shape_4

        idx_offsets = (
            coord0 * idx_stride_0
            + coord1 * idx_stride_1
            + coord2 * idx_stride_2
            + coord3 * idx_stride_3
            + coord4 * idx_stride_4
        )
        src_offsets = (
            coord0 * src_stride_0
            + coord1 * src_stride_1
            + coord2 * src_stride_2
            + coord3 * src_stride_3
            + coord4 * src_stride_4
        )

        idx = tl.load(index_ptr + idx_offsets, mask=mask, other=0).to(tl.int64)

        if DIM == 0:
            out_offsets = (
                idx * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 1:
            out_offsets = (
                coord0 * out_stride_0
                + idx * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 2:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + idx * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 3:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + idx * out_stride_3
                + coord4 * out_stride_4
            )
        else:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + idx * out_stride_4
            )

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)

        # CAS loop for product.
        stop = tl.where(mask, 0, 1).to(tl.int1)
        block_stop = False
        while not block_stop:
            cur_val = tl.load(out_ptr + out_offsets, mask=mask, other=0.0)
            new_val = tl.where(stop, cur_val, cur_val * src_val)
            cas_res = tl.atomic_cas(
                out_ptr + out_offsets, cur_val, new_val, sem="relaxed"
            )
            stop |= cur_val.to(tl.int32, bitcast=True) == cas_res.to(
                tl.int32, bitcast=True
            )
            block_stop = tl.sum(stop.to(tl.int32)) == BLOCK

        if USE_MASK:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_mean_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    count_ptr,
    mask_ptr,
    N,
    out_stride_dim,
    src_stride_dim,
    src_shape_dim,
    out_shape_dim,
    DIM: tl.constexpr,
    USE_MASK: tl.constexpr,
    src_stride_0,
    src_stride_1,
    src_stride_2,
    src_stride_3,
    src_stride_4,
    src_shape_0,
    src_shape_1,
    src_shape_2,
    src_shape_3,
    src_shape_4,
    idx_stride_0,
    idx_stride_1,
    idx_stride_2,
    idx_stride_3,
    idx_stride_4,
    out_stride_0,
    out_stride_1,
    out_stride_2,
    out_stride_3,
    out_stride_4,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        remaining = offsets
        coord0 = remaining // (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        coord1 = remaining // (src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_2 * src_shape_3 * src_shape_4)
        coord2 = remaining // (src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_3 * src_shape_4)
        coord3 = remaining // src_shape_4
        coord4 = remaining % src_shape_4

        idx_offsets = (
            coord0 * idx_stride_0
            + coord1 * idx_stride_1
            + coord2 * idx_stride_2
            + coord3 * idx_stride_3
            + coord4 * idx_stride_4
        )
        src_offsets = (
            coord0 * src_stride_0
            + coord1 * src_stride_1
            + coord2 * src_stride_2
            + coord3 * src_stride_3
            + coord4 * src_stride_4
        )

        idx = tl.load(index_ptr + idx_offsets, mask=mask, other=0).to(tl.int64)

        if DIM == 0:
            out_offsets = (
                idx * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 1:
            out_offsets = (
                coord0 * out_stride_0
                + idx * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 2:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + idx * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 3:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + idx * out_stride_3
                + coord4 * out_stride_4
            )
        else:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + idx * out_stride_4
            )

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)

        tl.atomic_add(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")
        ones_f = tl.full((BLOCK,), 1.0, dtype=tl.float32)
        tl.atomic_add(count_ptr + out_offsets, ones_f, mask=mask, sem="relaxed")

        if USE_MASK:
            ones_i = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones_i, mask=mask, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def scatter_reduce_amax_kernel(
    index_ptr,
    src_ptr,
    out_ptr,
    mask_ptr,
    N,
    out_stride_dim,
    src_stride_dim,
    src_shape_dim,
    out_shape_dim,
    DIM: tl.constexpr,
    IS_AMAX: tl.constexpr,
    USE_MASK: tl.constexpr,
    USE_CAS: tl.constexpr,
    src_stride_0,
    src_stride_1,
    src_stride_2,
    src_stride_3,
    src_stride_4,
    src_shape_0,
    src_shape_1,
    src_shape_2,
    src_shape_3,
    src_shape_4,
    idx_stride_0,
    idx_stride_1,
    idx_stride_2,
    idx_stride_3,
    idx_stride_4,
    out_stride_0,
    out_stride_1,
    out_stride_2,
    out_stride_3,
    out_stride_4,
    BLOCK: tl.constexpr,
    LOOP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    base_offsets = pid * BLOCK * LOOP + tl.arange(0, BLOCK)

    for i in range(LOOP):
        offsets = (base_offsets + i * BLOCK).to(tl.int64)
        mask = offsets < N

        remaining = offsets
        coord0 = remaining // (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_1 * src_shape_2 * src_shape_3 * src_shape_4)
        coord1 = remaining // (src_shape_2 * src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_2 * src_shape_3 * src_shape_4)
        coord2 = remaining // (src_shape_3 * src_shape_4)
        remaining = remaining % (src_shape_3 * src_shape_4)
        coord3 = remaining // src_shape_4
        coord4 = remaining % src_shape_4

        idx_offsets = (
            coord0 * idx_stride_0
            + coord1 * idx_stride_1
            + coord2 * idx_stride_2
            + coord3 * idx_stride_3
            + coord4 * idx_stride_4
        )
        src_offsets = (
            coord0 * src_stride_0
            + coord1 * src_stride_1
            + coord2 * src_stride_2
            + coord3 * src_stride_3
            + coord4 * src_stride_4
        )

        idx = tl.load(index_ptr + idx_offsets, mask=mask, other=0).to(tl.int64)

        if DIM == 0:
            out_offsets = (
                idx * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 1:
            out_offsets = (
                coord0 * out_stride_0
                + idx * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 2:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + idx * out_stride_2
                + coord3 * out_stride_3
                + coord4 * out_stride_4
            )
        elif DIM == 3:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + idx * out_stride_3
                + coord4 * out_stride_4
            )
        else:
            out_offsets = (
                coord0 * out_stride_0
                + coord1 * out_stride_1
                + coord2 * out_stride_2
                + coord3 * out_stride_3
                + idx * out_stride_4
            )

        src_val = tl.load(src_ptr + src_offsets, mask=mask, other=0).to(tl.float32)

        if USE_CAS:
            stop = tl.where(mask, 0, 1).to(tl.int1)
            block_stop = False
            while not block_stop:
                cur_val = tl.load(out_ptr + out_offsets, mask=mask, other=0.0)
                cur_bits = cur_val.to(tl.int32, bitcast=True)
                src_bits = src_val.to(tl.int32, bitcast=True)
                if IS_AMAX:
                    ordered_bits = tl.where(src_val > cur_val, src_bits, cur_bits)
                else:
                    ordered_bits = tl.where(src_val < cur_val, src_bits, cur_bits)
                new_bits = tl.where(src_val != src_val, src_bits, ordered_bits)
                new_bits = tl.where(cur_val != cur_val, cur_bits, new_bits)
                new_bits = tl.where(stop, cur_bits, new_bits)
                new_val = new_bits.to(tl.float32, bitcast=True)
                cas_res = tl.atomic_cas(
                    out_ptr + out_offsets, cur_val, new_val, sem="relaxed"
                )
                stop |= cur_bits == cas_res.to(tl.int32, bitcast=True)
                block_stop = tl.sum(stop.to(tl.int32)) == BLOCK
        else:
            if IS_AMAX:
                tl.atomic_max(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")
            else:
                tl.atomic_min(out_ptr + out_offsets, src_val, mask=mask, sem="relaxed")

        if USE_MASK:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(mask_ptr + out_offsets, ones, mask=mask, sem="relaxed")


def scatter_reduce(inp, dim, index, src, reduce, *, include_self=True):
    """Triton-accelerated scatter_reduce operation.

    Scatters src values into the output tensor at positions determined by index,
    applying the specified reduction. Supports sum, prod, mean, amax, amin.

    Args:
        inp: Input tensor (1D-5D).
        dim: Dimension along which to scatter.
        index: Index tensor mapping source elements to output positions.
        src: Source tensor containing values to scatter.
        reduce: Reduction mode - "sum", "prod", "mean", "amax", or "amin".
        include_self: If True, include inp values in the reduction.

    Returns:
        Output tensor with same shape and dtype as inp.
    """
    assert reduce in (
        "sum",
        "prod",
        "mean",
        "amax",
        "amin",
    ), f"Unsupported reduce: {reduce}"
    assert inp.ndim <= 5, f"scatter_reduce supports up to 5D tensors, got {inp.ndim}D"

    inp.size(dim)
    dim = dim % inp.ndim
    padded_dim = dim + (5 - inp.ndim)

    out_stride_dim = inp.stride(dim)
    out_shape_dim = inp.size(dim)
    src_stride_dim = src.stride(dim)
    src_shape_dim = src.size(dim)
    N = index.numel()

    # Avoid double clone: merge contiguous + float32 cast
    inp_f32 = inp.to(torch.float32).contiguous()

    if include_self:
        out = inp_f32.clone()
    else:
        if reduce in ("sum", "mean"):
            out = torch.zeros_like(inp_f32)
        elif reduce == "prod":
            out = torch.ones_like(inp_f32)
        elif reduce == "amax":
            out = torch.full_like(inp_f32, float("-inf"))
        elif reduce == "amin":
            out = torch.full_like(inp_f32, float("inf"))

    if N == 0:
        return inp_f32.to(inp.dtype)

    use_mask = not include_self
    if use_mask:
        reduced_mask = torch.zeros(out.shape, dtype=torch.int32, device=inp.device)

    if reduce == "mean":
        if include_self:
            count = torch.ones_like(out, dtype=torch.float32)
        else:
            count = torch.zeros_like(out, dtype=torch.float32)

    src = src.contiguous()
    index = index.contiguous()

    # Convert strides/shapes to int64 to avoid overflow in kernel arithmetic
    src_shapes = [int(x) for x in _pad5(list(src.shape), 1)]
    src_strides_p = [int(x) for x in _pad5(list(src.stride()), 0)]
    idx_strides_p = [int(x) for x in _pad5(list(index.stride()), 0)]
    out_strides_p = [int(x) for x in _pad5(list(out.stride()), 0)]

    def grid(meta):
        return (triton.cdiv(N, meta["BLOCK"] * meta["LOOP"]),)

    dummy_mask = torch.empty(1, dtype=torch.int32, device=inp.device)
    mask_ptr = reduced_mask if use_mask else dummy_mask

    # Use 2D fast path for 2D tensors (most common case)
    use_2d = inp.ndim == 2

    # For 2D kernels, use raw dim (0 or 1) instead of padded_dim
    dim_2d = dim

    if reduce == "sum":
        if use_2d:
            src_ncols = src.shape[1]
            out_ncols = out.shape[1]
            scatter_reduce_sum_2d_kernel[grid](
                index,
                src,
                out,
                mask_ptr,
                N,
                src_ncols,
                out_ncols,
                dim_2d,
                use_mask,
                BLOCK=128,
                LOOP=4,
            )
        else:
            scatter_reduce_sum_kernel[grid](
                index,
                src,
                out,
                mask_ptr,
                N,
                out_stride_dim,
                src_stride_dim,
                src_shape_dim,
                out_shape_dim,
                padded_dim,
                use_mask,
                src_strides_p[0],
                src_strides_p[1],
                src_strides_p[2],
                src_strides_p[3],
                src_strides_p[4],
                src_shapes[0],
                src_shapes[1],
                src_shapes[2],
                src_shapes[3],
                src_shapes[4],
                idx_strides_p[0],
                idx_strides_p[1],
                idx_strides_p[2],
                idx_strides_p[3],
                idx_strides_p[4],
                out_strides_p[0],
                out_strides_p[1],
                out_strides_p[2],
                out_strides_p[3],
                out_strides_p[4],
                BLOCK=128,
                LOOP=4,
            )
    elif reduce == "prod":
        if use_2d:
            src_ncols = src.shape[1]
            out_ncols = out.shape[1]
            scatter_reduce_prod_2d_kernel[grid](
                index,
                src,
                out,
                mask_ptr,
                N,
                src_ncols,
                out_ncols,
                dim_2d,
                use_mask,
                BLOCK=128,
                LOOP=4,
            )
        else:
            scatter_reduce_prod_kernel[grid](
                index,
                src,
                out,
                mask_ptr,
                N,
                out_stride_dim,
                src_stride_dim,
                src_shape_dim,
                out_shape_dim,
                padded_dim,
                use_mask,
                src_strides_p[0],
                src_strides_p[1],
                src_strides_p[2],
                src_strides_p[3],
                src_strides_p[4],
                src_shapes[0],
                src_shapes[1],
                src_shapes[2],
                src_shapes[3],
                src_shapes[4],
                idx_strides_p[0],
                idx_strides_p[1],
                idx_strides_p[2],
                idx_strides_p[3],
                idx_strides_p[4],
                out_strides_p[0],
                out_strides_p[1],
                out_strides_p[2],
                out_strides_p[3],
                out_strides_p[4],
                BLOCK=128,
                LOOP=4,
            )
    elif reduce == "mean":
        if use_2d:
            src_ncols = src.shape[1]
            out_ncols = out.shape[1]
            scatter_reduce_mean_2d_kernel[grid](
                index,
                src,
                out,
                count,
                mask_ptr,
                N,
                src_ncols,
                out_ncols,
                dim_2d,
                use_mask,
                BLOCK=128,
                LOOP=4,
            )
        else:
            scatter_reduce_mean_kernel[grid](
                index,
                src,
                out,
                count,
                mask_ptr,
                N,
                out_stride_dim,
                src_stride_dim,
                src_shape_dim,
                out_shape_dim,
                padded_dim,
                use_mask,
                src_strides_p[0],
                src_strides_p[1],
                src_strides_p[2],
                src_strides_p[3],
                src_strides_p[4],
                src_shapes[0],
                src_shapes[1],
                src_shapes[2],
                src_shapes[3],
                src_shapes[4],
                idx_strides_p[0],
                idx_strides_p[1],
                idx_strides_p[2],
                idx_strides_p[3],
                idx_strides_p[4],
                out_strides_p[0],
                out_strides_p[1],
                out_strides_p[2],
                out_strides_p[3],
                out_strides_p[4],
                BLOCK=128,
                LOOP=4,
            )
        has_contributions = count > 0
        count = torch.clamp(count, min=1.0)
        out = out / count
        out = torch.where(has_contributions, out, inp_f32)
    elif reduce in ("amax", "amin"):
        use_cas = inp.dtype.is_floating_point
        if use_2d:
            src_ncols = src.shape[1]
            out_ncols = out.shape[1]
            scatter_reduce_amax_2d_kernel[grid](
                index,
                src,
                out,
                mask_ptr,
                N,
                src_ncols,
                out_ncols,
                dim_2d,
                reduce == "amax",
                use_mask,
                use_cas,
                BLOCK=128,
                LOOP=4,
            )
        else:
            scatter_reduce_amax_kernel[grid](
                index,
                src,
                out,
                mask_ptr,
                N,
                out_stride_dim,
                src_stride_dim,
                src_shape_dim,
                out_shape_dim,
                padded_dim,
                reduce == "amax",
                use_mask,
                use_cas,
                src_strides_p[0],
                src_strides_p[1],
                src_strides_p[2],
                src_strides_p[3],
                src_strides_p[4],
                src_shapes[0],
                src_shapes[1],
                src_shapes[2],
                src_shapes[3],
                src_shapes[4],
                idx_strides_p[0],
                idx_strides_p[1],
                idx_strides_p[2],
                idx_strides_p[3],
                idx_strides_p[4],
                out_strides_p[0],
                out_strides_p[1],
                out_strides_p[2],
                out_strides_p[3],
                out_strides_p[4],
                BLOCK=128,
                LOOP=4,
            )

    if use_mask and reduce != "mean":
        unreduced = reduced_mask == 0
        out = torch.where(unreduced, inp_f32, out)

    return out.to(inp.dtype)


def bench_scatter_reduce(rows, cols, dim):
    x = torch.randn(rows, cols, dtype=torch.float32)
    values = torch.randn_like(x)
    index = torch.randint(x.size(dim), x.shape, dtype=torch.int64)
    benchmark.compare_providers(
        f"scatter_reduce(rows={rows}, cols={cols}, dim={dim})",
        {
            "torch": lambda: torch.scatter_reduce(x, dim, index, values, reduce="amax"),
            "triton-riscv": lambda: scatter_reduce(
                x, dim, index, values, reduce="amax"
            ),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (16384, 8192, 0),
        (32768, 4096, 0),
        (12288, 12288, 0),
    ]:
        bench_scatter_reduce(*shape)
