import math
import os
from functools import reduce

import torch
import triton
import triton.language as tl

from .zeros import zero_


def dim_compress(inp, dims):
    if isinstance(dims, int):
        dims = [dims]
    dim = inp.ndim
    stride = inp.stride()
    batch_dim = [i for i in range(dim) if i not in dims]
    sorted_reduction_dim = sorted(dims, key=lambda x: stride[x], reverse=True)
    order = batch_dim + sorted_reduction_dim
    return inp.permute(order).contiguous()


@triton.jit
def sum_kernel_1(inp, mid, M, BLOCK_SIZE: tl.constexpr):
    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M

    inp_val = tl.load(inp_ptrs, mask=mask, other=0).to(cdtype)
    sum_val = tl.sum(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, sum_val)


@triton.jit
def sum_kernel_1_fp32_loop(
    inp,
    mid,
    M,
    CHUNK_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FULL_CHUNKS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * CHUNK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for start in range(0, CHUNK_SIZE, BLOCK_SIZE):
        chunk_offsets = offsets + start
        if FULL_CHUNKS:
            values = tl.load(inp + chunk_offsets)
        else:
            values = tl.load(inp + chunk_offsets, mask=chunk_offsets < M, other=0.0)
        acc += values

    tl.store(mid + pid, tl.sum(acc, axis=0))


@triton.jit
def sum_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    if tl.constexpr(mid.dtype.element_ty == tl.float16) or tl.constexpr(
        mid.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = mid.dtype.element_ty

    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    mid_val = tl.load(mid_ptrs, mask=mask, other=0).to(cdtype)
    sum_val = tl.sum(mid_val)
    tl.store(out, sum_val)


def _sum_full(
    inp: torch.Tensor,
    out: torch.Tensor | None,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    try_native = None
    if os.getenv("TRITON_RISCV_K3_RVV_SUM") == "1":
        from ._k3_rvv_sum import can_use_k3_rvv_sum, try_k3_rvv_sum

        if can_use_k3_rvv_sum(inp, out, dtype):
            try_native = try_k3_rvv_sum

    if try_native is None:
        inp = inp.contiguous()
    if dtype is None:
        dtype = inp.dtype
        if dtype is torch.bool:
            inp = inp.to(torch.int64)
            dtype = torch.int64

    result = out if out is not None else torch.empty([], dtype=dtype, device=inp.device)

    M = inp.numel()
    if M == 0:
        return zero_(result)
    if try_native is not None and try_native(inp, result, M):
        return result

    use_loop = (
        inp.dtype is torch.float32
        and inp.device.type == "cpu"
        and dtype is torch.float32
        and result.dtype is torch.float32
        and M >= 65536
    )
    if use_loop:
        # Lane accumulation avoids one horizontal reduction per input vector;
        # scaling chunks keeps the second-stage partial array bounded.
        chunk_size = max(4096, triton.next_power_of_2(triton.cdiv(M, 4096)))
    else:
        chunk_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))

    mid_size = triton.cdiv(M, chunk_size)
    block_mid = triton.next_power_of_2(mid_size)
    mid = torch.empty((mid_size,), dtype=dtype, device=inp.device)
    if use_loop:
        sum_kernel_1_fp32_loop[(mid_size,)](
            inp,
            mid,
            M,
            CHUNK_SIZE=chunk_size,
            BLOCK_SIZE=256,
            FULL_CHUNKS=M % chunk_size == 0,
        )
    else:
        sum_kernel_1[(mid_size, 1, 1)](inp, mid, M, chunk_size)

    sum_kernel_2[(1, 1, 1)](mid, result, mid_size, block_mid)
    return result


def sum(inp, *, dtype=None):
    return _sum_full(inp, None, dtype)


def sum_out(inp, *, dtype=None, out):
    return _sum_full(inp, out, dtype)


@triton.jit
def sum_dim_kernel_non_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)[None, :]

    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)[:, None]
        inp_offset = pid_m * N * K + n_offsets * K + k_offsets
        mask = (n_offsets < N) & (k_offsets < K)
        input_ptrs = input_ptr + inp_offset
        inp = tl.load(input_ptrs, mask=mask, other=0).to(cdtype)
        out = tl.sum(inp, axis=0, keep_dims=True)
        out_offset = pid_m * K + k_offsets
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out, mask=k_offsets < K)
    else:
        sum = tl.zeros([TILE_N, TILE_K], dtype=cdtype)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)[:, None]
            inp_offsets = pid_m * N * K + n_offsets * K + k_offsets
            mask = (n_offsets < N) & (k_offsets < K)
            inp = tl.load(input_ptr + inp_offsets, mask=mask, other=0).to(cdtype)
            sum += inp
        out = tl.sum(sum, axis=0, keep_dims=True)
        out_offset = pid_m * K + k_offsets
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out, mask=k_offsets < K)


@triton.jit
def sum_dim_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid_m = tl.program_id(0)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        inp_offset = pid_m * N + n_offsets
        input_ptrs = input_ptr + inp_offset
        mask = n_offsets < N
        inp = tl.load(input_ptrs, mask=mask, other=0).to(cdtype)
        out = tl.sum(inp, axis=0)
        out_offset = pid_m
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out)
    else:
        sum = tl.zeros([TILE_N], dtype=cdtype)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            inp_offsets = pid_m * N + n_offsets
            mask = n_offsets < N
            inp = tl.load(input_ptr + inp_offsets, mask=mask, other=0).to(cdtype)
            sum += inp
        out = tl.sum(sum, axis=0)
        out_offset = pid_m
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out)


@triton.jit
def sum_dim_kernel(inp, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    pid = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inp = inp + pid * N
    out = out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask
        a = tl.load(inp + cols, mask, other=0).to(cdtype)
        _sum += a
    sum = tl.sum(_sum, axis=1)[:, None]
    tl.store(out, sum, row_mask)


def sum_dim_comm(inp, dim=None, keepdim=False, *, dtype=None, out=None):
    if dtype is None:
        dtype = inp.dtype
        if dtype is torch.bool:
            dtype = torch.int64

    if dim is None:
        result = torch.sum(inp, dtype=dtype)
        if keepdim:
            result = result.reshape([1] * inp.ndim)
        return result

    if dim == []:
        if not keepdim:
            return sum(inp, dtype=dtype)
        else:
            dim_num = inp.ndim
            return torch.reshape(sum(inp, dtype=dtype), [1] * dim_num)

    shape = list(inp.shape)
    dim = [dim] if isinstance(dim, int) else list(dim)
    dim = [d % inp.ndim for d in dim]

    if len(dim) == 1:
        dim = dim[0]
        N = inp.shape[dim]
        M = reduce(lambda x, y: x * y, shape[:dim], 1)
        inp = inp.contiguous()
        K = inp.numel() // M // N
        shape[dim] = 1
        _out_provided = out is not None
        if _out_provided:
            if keepdim:
                out.resize_(shape)
            else:
                out.resize_(shape[:dim] + shape[dim + 1 :])
        else:
            out = torch.empty(shape, dtype=dtype, device=inp.device)

        if K > 1:
            TILE_N = 128
            TILE_K = min(K, 128)
            grid = (M, triton.cdiv(K, TILE_K))
            sum_dim_kernel_non_inner[grid](
                out,
                inp,
                M,
                N,
                K,
                TILE_N=TILE_N,
                TILE_K=TILE_K,
                ONE_TILE_PER_CTA=True,
            )
        else:
            TILE_N = triton.next_power_of_2(N)
            if TILE_N > 8192:
                TILE_N = 8192
            grid = (M,)
            sum_dim_kernel_inner[grid](
                out,
                inp,
                M,
                N,
                TILE_N=TILE_N,
                ONE_TILE_PER_CTA=True,
            )
        if not keepdim and not _out_provided:
            out = out.squeeze(dim=dim)
        return out
    else:
        inp = dim_compress(inp, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = inp.numel() // N
        _out_provided = out is not None
        if _out_provided:
            dim_set = set(dim)
            if keepdim:
                out.resize_(shape)
            else:
                out.resize_([s for i, s in enumerate(shape) if i not in dim_set])
        else:
            out = torch.empty(shape, dtype=dtype, device=inp.device)

        def grid(meta):
            return (triton.cdiv(M, meta["BLOCK_M"]),)

        sum_dim_kernel[grid](inp, out, M, N, BLOCK_M=128, BLOCK_N=128)
        if not keepdim and not _out_provided:
            for d in sorted(dim, reverse=True):
                out = out.squeeze(dim=d)
        return out


def sum_dim(inp, dim=None, keepdim=False, *, dtype=None):
    if inp.numel() == 0:
        if dtype is None:
            dtype = inp.dtype
        if dtype is torch.bool:
            dtype = torch.int64

        out_shape = list(inp.shape)
        if dim is None:
            if keepdim:
                out_shape = [1] * len(out_shape)
            else:
                out_shape = []
        elif isinstance(dim, (list, tuple)) and len(dim) == 0:
            if keepdim:
                out_shape = [1] * len(out_shape)
            else:
                out_shape = []
        else:
            dims_to_reduce = dim if isinstance(dim, (list, tuple)) else [dim]
            if keepdim:
                for d in dims_to_reduce:
                    out_shape[d % inp.ndim] = 1
            else:
                sorted_dims_to_remove = sorted(
                    dims_to_reduce, key=lambda x: x % inp.ndim, reverse=True
                )
                for d in sorted_dims_to_remove:
                    index_to_remove = d % inp.ndim
                    out_shape.pop(index_to_remove)
        out = torch.empty(out_shape, dtype=dtype, device=inp.device)
        zero_(out)
        return out
    return sum_dim_comm(inp, dim, keepdim, dtype=dtype)


def sum_dim_out(inp, dim=None, keepdim=False, *, dtype=None, out):
    return sum_dim_comm(inp, dim, keepdim, dtype=dtype, out=out)
