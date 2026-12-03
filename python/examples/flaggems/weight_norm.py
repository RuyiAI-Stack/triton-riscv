"""Triton implementation of the FlagGems fused weight normalization.

Ported from upstream FlagGems fused/weight_norm.py, with the fused
dim==0 / dim==ndim-1 kernels it delegates to (upstream
ops/weightnorm.py) inlined so the module stays one-file-per-op.

    out = v * g / ||v||_2     (norm over every axis except ``dim``)

The autograd wrapper keeps the upstream dispatch split:
  - dim == 0 or dim == ndim - 1  -> fused kernels (one program per norm
    row/column block, two sweeps over the reduced axis),
  - interior dims (e.g. dim == 1 on a 3-D tensor) -> the except-dim
    kernels, whose (m, n, k) decomposition views v as
    [prod(shape[:dim]), shape[dim], prod(shape[dim+1:])] and reduces over
    the m*k slab per n row.  Routing an interior dim through the fused
    kernels would norm over the wrong axes.

Backward (both paths):
    grad_v = g * (grad / norm - v * <v, grad> / norm**3)
    grad_g = <v, grad> / norm

``norm`` is sqrt(sum(v**2) + float32-tiny) as computed in forward and is
always stored float32 (upstream fused behavior), so the fp16 entry stays
precise.  Zero-norm rows yield NaN exactly like aten::_weight_norm.

Porting notes (repo conventions):
  - @libentry / @triton.autotune stripped: fixed 64-row tiles and
    power-of-2 column tiles capped at 256.
  - ext.program_id -> tl.program_id; tl_extra_shim.pow(norm, 3) -> cubing
    by multiplication; ``and`` masks -> ``&``.
"""

import math

import torch
import triton
import triton.language as tl

_EPS = torch.finfo(torch.float32).tiny


@triton.jit(do_not_specialize=["eps"])
def weight_norm_kernel_last(
    output,
    norm,
    v,
    g,
    M,
    N,
    eps,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    # dim == ndim - 1: each program norms one column block across all M rows.
    tx = tl.arange(0, BLOCK_COL_SIZE)[:, None]
    bx = tl.program_id(axis=0) * BLOCK_COL_SIZE
    col_offset = bx + tx
    col_mask = col_offset < N

    ty = tl.arange(0, BLOCK_ROW_SIZE)[None, :]
    v_block = tl.zeros([BLOCK_COL_SIZE, BLOCK_ROW_SIZE], dtype=tl.float32)
    for base in range(0, M, BLOCK_ROW_SIZE):
        row_offset = base + ty
        mask = (row_offset < M) & col_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_block += v_value * v_value

    normalized = tl.sqrt(tl.sum(v_block, axis=1) + eps)
    tl.store(norm + col_offset, normalized[:, None], mask=col_mask)
    g_value = tl.load(g + col_offset, mask=col_mask, other=0.0).to(tl.float32)

    for base in range(0, M, BLOCK_ROW_SIZE):
        row_offset = base + ty
        mask = (row_offset < M) & col_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_vec = v_value / normalized[:, None]
        out = v_vec * g_value
        tl.store(output + row_offset * N + col_offset, out, mask=mask)


@triton.jit(do_not_specialize=["eps"])
def weight_norm_kernel_first(
    output,
    norm,
    v,
    g,
    M,
    N,
    eps,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    # dim == 0: each program norms one row block across all N columns.
    ty = tl.arange(0, BLOCK_ROW_SIZE)[:, None]
    by = tl.program_id(axis=0) * BLOCK_ROW_SIZE
    row_offset = by + ty
    row_mask = row_offset < M

    tx = tl.arange(0, BLOCK_COL_SIZE)[None, :]
    v_block = tl.zeros([BLOCK_ROW_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)
    for base in range(0, N, BLOCK_COL_SIZE):
        col_offset = base + tx
        mask = (col_offset < N) & row_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_block += v_value * v_value

    normalized = tl.sqrt(tl.sum(v_block, axis=1) + eps)
    tl.store(norm + row_offset, normalized[:, None], mask=row_mask)
    g_value = tl.load(g + row_offset, mask=row_mask, other=0.0).to(tl.float32)

    for base in range(0, N, BLOCK_COL_SIZE):
        col_offset = base + tx
        mask = (col_offset < N) & row_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_vec = v_value / normalized[:, None]
        out = v_vec * g_value
        tl.store(output + row_offset * N + col_offset, out, mask=mask)


@triton.jit(do_not_specialize=["eps"])
def weight_norm_bwd_kernel_last(
    v_grad,
    g_grad,
    w,
    v,
    g,
    norm,
    M,
    N,
    eps,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    tx = tl.arange(0, BLOCK_COL_SIZE)[:, None]
    bx = tl.program_id(axis=0) * BLOCK_COL_SIZE
    col_offset = tx + bx
    col_mask = col_offset < N

    g_value = tl.load(g + col_offset, mask=col_mask, other=0.0).to(tl.float32)
    norm_value = tl.load(norm + col_offset, mask=col_mask, other=0.0).to(tl.float32)
    norm_1 = 1 / (norm_value + eps)
    norm_3 = norm_1 * norm_1 * norm_1

    ty = tl.arange(0, BLOCK_ROW_SIZE)[None, :]

    vw_block = tl.zeros([BLOCK_COL_SIZE, BLOCK_ROW_SIZE], dtype=tl.float32)
    for base in range(0, M, BLOCK_ROW_SIZE):
        row_offset = base + ty
        mask = (row_offset < M) & col_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        w_value = tl.load(w + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        vw_block += v_value * w_value
    vw_sum = tl.sum(vw_block, 1)[:, None]

    for base in range(0, M, BLOCK_ROW_SIZE):
        row_offset = base + ty
        mask = (row_offset < M) & col_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        w_value = tl.load(w + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_grad_value = g_value * (w_value * norm_1 - v_value * norm_3 * vw_sum)
        tl.store(v_grad + row_offset * N + col_offset, v_grad_value, mask=mask)

    g_grad_value = vw_sum / (norm_value + eps)
    tl.store(g_grad + col_offset, g_grad_value, mask=col_mask)


@triton.jit(do_not_specialize=["eps"])
def weight_norm_bwd_kernel_first(
    v_grad,
    g_grad,
    w,
    v,
    g,
    norm,
    M,
    N,
    eps,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    ty = tl.arange(0, BLOCK_ROW_SIZE)[:, None]
    by = tl.program_id(axis=0) * BLOCK_ROW_SIZE
    row_offset = by + ty
    row_mask = row_offset < M

    g_value = tl.load(g + row_offset, mask=row_mask, other=0.0).to(tl.float32)
    norm_value = tl.load(norm + row_offset, mask=row_mask, other=0.0).to(tl.float32)
    norm_1 = 1 / (norm_value + eps)
    norm_3 = norm_1 * norm_1 * norm_1

    tx = tl.arange(0, BLOCK_COL_SIZE)[None, :]

    v_block = tl.zeros([BLOCK_ROW_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)
    for base in range(0, N, BLOCK_COL_SIZE):
        col_offset = base + tx
        mask = (col_offset < N) & row_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        w_value = tl.load(w + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_block += v_value * w_value
    vw_sum = tl.sum(v_block, 1)[:, None]

    for base in range(0, N, BLOCK_COL_SIZE):
        col_offset = base + tx
        mask = (col_offset < N) & row_mask
        v_value = tl.load(v + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        w_value = tl.load(w + row_offset * N + col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        v_grad_value = g_value * (w_value * norm_1 - v_value * norm_3 * vw_sum)
        tl.store(v_grad + row_offset * N + col_offset, v_grad_value, mask=mask)

    g_grad_value = vw_sum / (norm_value + eps)
    tl.store(g_grad + row_offset, g_grad_value, mask=row_mask)


@triton.jit(do_not_specialize=["eps"])
def weight_norm_except_dim_kernel(
    output,
    norm,
    v,
    g,
    v_shape0,
    v_shape1,
    v_shape2,
    eps,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    # Interior dim: v viewed as (v_shape0, v_shape1, v_shape2); each program
    # handles BLOCK_ROW_SIZE rows of the dim axis and reduces over the
    # m*k slab in BLOCK_COL_SIZE chunks.
    tid_m = tl.arange(0, BLOCK_ROW_SIZE)[:, None]
    pid = tl.program_id(axis=0) * BLOCK_ROW_SIZE
    row_offset = pid + tid_m
    row_mask = row_offset < v_shape1

    tid_n = tl.arange(0, BLOCK_COL_SIZE)[None, :]
    v_block = tl.zeros([BLOCK_ROW_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)
    for base in range(0, v_shape0 * v_shape2, BLOCK_COL_SIZE):
        col_offset = base + tid_n
        m_idx = col_offset // v_shape2
        k_idx = col_offset % v_shape2

        mask = (m_idx < v_shape0) & row_mask

        v_offsets = m_idx * v_shape1 * v_shape2 + row_offset * v_shape2 + k_idx
        v_value = tl.load(v + v_offsets, mask=mask, other=0.0).to(tl.float32)
        v_block += v_value * v_value
    v_sum = tl.sum(v_block, axis=1) + eps
    v_norm = tl.sqrt(v_sum[:, None])
    tl.store(norm + row_offset, v_norm, mask=row_mask)

    g_value = tl.load(g + row_offset, mask=row_mask, other=0.0).to(tl.float32)
    for base in range(0, v_shape0 * v_shape2, BLOCK_COL_SIZE):
        col_offset = base + tid_n
        m_idx = col_offset // v_shape2
        k_idx = col_offset % v_shape2

        mask = (m_idx < v_shape0) & row_mask

        v_offsets = m_idx * v_shape1 * v_shape2 + row_offset * v_shape2 + k_idx
        v_value = tl.load(v + v_offsets, mask=mask, other=0.0).to(tl.float32)
        out = v_value * g_value / v_norm
        tl.store(output + v_offsets, out, mask=mask)


@triton.jit(do_not_specialize=["eps"])
def weight_norm_except_dim_bwd_kernel(
    v_grad,
    g_grad,
    grad,
    v,
    g,
    norm,
    v_shape0,
    v_shape1,
    v_shape2,
    eps,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    tid_m = tl.arange(0, BLOCK_ROW_SIZE)[:, None]
    pid = tl.program_id(axis=0) * BLOCK_ROW_SIZE
    row_offset = pid + tid_m
    row_mask = row_offset < v_shape1

    g_value = tl.load(g + row_offset, mask=row_mask, other=0.0).to(tl.float32)
    norm_value = tl.load(norm + row_offset, mask=row_mask, other=0.0).to(tl.float32)

    tid_n = tl.arange(0, BLOCK_COL_SIZE)[None, :]

    # norm_value is already sqrt(sum(v^2) + eps) from forward, safe to
    # divide directly
    norm_1 = 1 / norm_value
    norm_cu = norm_value * norm_value * norm_value

    v_block = tl.zeros([BLOCK_ROW_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)
    for base in range(0, v_shape0 * v_shape2, BLOCK_COL_SIZE):
        col_offset = base + tid_n
        m_idx = col_offset // v_shape2
        k_idx = col_offset % v_shape2

        mask = (m_idx < v_shape0) & row_mask

        v_offsets = m_idx * v_shape1 * v_shape2 + row_offset * v_shape2 + k_idx
        v_value = tl.load(v + v_offsets, mask=mask, other=0.0).to(tl.float32)
        grad_value = tl.load(grad + v_offsets, mask=mask, other=0.0).to(tl.float32)
        v_block += v_value * grad_value
    vw_sum = tl.sum(v_block, axis=1)[:, None]

    for base in range(0, v_shape0 * v_shape2, BLOCK_COL_SIZE):
        col_offset = base + tid_n
        m_idx = col_offset // v_shape2
        k_idx = col_offset % v_shape2

        mask = (m_idx < v_shape0) & row_mask

        v_offsets = m_idx * v_shape1 * v_shape2 + row_offset * v_shape2 + k_idx
        v_value = tl.load(v + v_offsets, mask=mask, other=0.0).to(tl.float32)
        grad_value = tl.load(grad + v_offsets, mask=mask, other=0.0).to(tl.float32)
        # v_grad = g * (grad / norm - v * <v, grad> / norm^3)
        v_grad_value = g_value * (grad_value * norm_1 - v_value * vw_sum / norm_cu)
        tl.store(v_grad + v_offsets, v_grad_value, mask=mask)

    # g_grad = <v, grad> / norm
    g_grad_value = vw_sum * norm_1
    tl.store(g_grad + row_offset, g_grad_value, mask=row_mask)


def _fused_config(reduced_num):
    return min(triton.next_power_of_2(reduced_num), 256)


def weight_norm_interface(v, g, dim):
    v = v.contiguous()
    g = g.contiguous()
    output = torch.empty_like(v)
    norm = torch.empty_like(g, dtype=torch.float32)
    if dim == 0:
        M = v.shape[0]
        N = math.prod(v.shape[1:])
        BLOCK_ROW_SIZE = 64
        BLOCK_COL_SIZE = _fused_config(N)
        grid = (triton.cdiv(M, BLOCK_ROW_SIZE),)
        weight_norm_kernel_first[grid](
            output,
            norm,
            v,
            g,
            M,
            N,
            eps=_EPS,
            BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
            BLOCK_COL_SIZE=BLOCK_COL_SIZE,
        )
    else:
        M = math.prod(v.shape[:dim])
        N = v.shape[dim]
        BLOCK_ROW_SIZE = 64
        BLOCK_COL_SIZE = _fused_config(N)
        grid = (triton.cdiv(N, BLOCK_COL_SIZE),)
        weight_norm_kernel_last[grid](
            output,
            norm,
            v,
            g,
            M,
            N,
            eps=_EPS,
            BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
            BLOCK_COL_SIZE=BLOCK_COL_SIZE,
        )
    return output, norm


def weight_norm_interface_backward(grad, saved_v, saved_g, saved_norms, dim):
    grad = grad.contiguous()
    saved_v = saved_v.contiguous()
    saved_g = saved_g.contiguous()
    saved_norms = saved_norms.contiguous()
    v_grad = torch.empty_like(saved_v)
    g_grad = torch.empty_like(saved_g)

    if dim == 0:
        M = saved_v.shape[0]
        N = math.prod(saved_v.shape[1:])
        BLOCK_ROW_SIZE = 64
        BLOCK_COL_SIZE = _fused_config(N)
        grid = (triton.cdiv(M, BLOCK_ROW_SIZE),)
        weight_norm_bwd_kernel_first[grid](
            v_grad,
            g_grad,
            grad,
            saved_v,
            saved_g,
            saved_norms,
            M,
            N,
            eps=_EPS,
            BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
            BLOCK_COL_SIZE=BLOCK_COL_SIZE,
        )
    else:
        M = math.prod(saved_v.shape[:dim])
        N = saved_v.shape[dim]
        BLOCK_ROW_SIZE = 64
        BLOCK_COL_SIZE = _fused_config(N)
        grid = (triton.cdiv(N, BLOCK_COL_SIZE),)
        weight_norm_bwd_kernel_last[grid](
            v_grad,
            g_grad,
            grad,
            saved_v,
            saved_g,
            saved_norms,
            M,
            N,
            eps=_EPS,
            BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
            BLOCK_COL_SIZE=BLOCK_COL_SIZE,
        )
    return v_grad, g_grad


def weight_norm_except_dim(v, g, dim):
    v = v.contiguous()
    g = g.contiguous()
    output = torch.empty_like(v)
    norm = torch.empty_like(g, dtype=torch.float32)
    v_shape = [
        math.prod(v.shape[:dim]),
        v.shape[dim],
        math.prod(v.shape[dim + 1 :]),
    ]

    BLOCK_ROW_SIZE = 64
    BLOCK_COL_SIZE = _fused_config(v_shape[0] * v_shape[2])
    grid = (triton.cdiv(v_shape[1], BLOCK_ROW_SIZE),)
    weight_norm_except_dim_kernel[grid](
        output,
        norm,
        v,
        g,
        v_shape[0],
        v_shape[1],
        v_shape[2],
        eps=_EPS,
        BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
        BLOCK_COL_SIZE=BLOCK_COL_SIZE,
    )
    return output, norm


def weight_norm_except_dim_backward(grad, v, g, norm, dim):
    grad = grad.contiguous()
    v = v.contiguous()
    g = g.contiguous()
    norm = norm.contiguous()
    v_grad = torch.empty_like(v)
    g_grad = torch.empty_like(g)
    v_shape = [
        math.prod(v.shape[:dim]),
        v.shape[dim],
        math.prod(v.shape[dim + 1 :]),
    ]

    BLOCK_ROW_SIZE = 64
    BLOCK_COL_SIZE = _fused_config(v_shape[0] * v_shape[2])
    grid = (triton.cdiv(v_shape[1], BLOCK_ROW_SIZE),)
    weight_norm_except_dim_bwd_kernel[grid](
        v_grad,
        g_grad,
        grad,
        v,
        g,
        norm,
        v_shape[0],
        v_shape[1],
        v_shape[2],
        eps=_EPS,
        BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
        BLOCK_COL_SIZE=BLOCK_COL_SIZE,
    )
    return v_grad, g_grad


class WeightNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, g, dim=0):
        dim = dim % v.ndim
        can_use_fused = dim == 0 or dim == v.ndim - 1
        if can_use_fused:
            output, norm = weight_norm_interface(v, g, dim)
        else:
            output, norm = weight_norm_except_dim(v, g, dim)
        ctx.save_for_backward(v, g, norm)
        ctx.dim = dim
        ctx.can_use_fused = can_use_fused
        return output

    @staticmethod
    def backward(ctx, grad):
        v, g, norm = ctx.saved_tensors
        dim = ctx.dim
        if ctx.can_use_fused:
            v_grad, g_grad = weight_norm_interface_backward(grad, v, g, norm, dim)
        else:
            v_grad, g_grad = weight_norm_except_dim_backward(grad, v, g, norm, dim)
        return v_grad, g_grad, None


def weight_norm(v, g, dim=0):
    return WeightNorm.apply(v, g, dim)
