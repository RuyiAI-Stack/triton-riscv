from pathlib import Path
import sys
import triton.language as tl
import triton
import math
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit(do_not_specialize=["n_elements"])
def _copy_to_out_kernel(src, dst, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    vals = tl.load(src + offset, mask=mask)
    tl.store(dst + offset, vals, mask=mask)


def _write_back(src, dst):
    """Write a contiguous computed result back into the caller-provided output
    tensor ``dst``. Contiguous destinations are written directly by a Triton
    copy kernel; non-contiguous layouts fall back to ``copy_``."""
    if dst.is_contiguous():
        n_elements = src.numel()
        if n_elements == 0:
            return
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _copy_to_out_kernel[grid](
            src.reshape(-1), dst.reshape(-1), n_elements, BLOCK_SIZE
        )
    else:
        dst.copy_(src)


@triton.jit
def add_base_min_abc_kernel(
    out,
    out_indices,
    partial_min,
    partial_min_indices,
    B,
    C,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid_a = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    a_idx = pid_a
    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_idx = pid_c

    base_offset = a_idx * B * C + c_idx
    offset = base_offset + b_idx * C
    base_part_offset = a_idx * part_num * C + c_idx
    last_part_offset = base_part_offset + (pid_b - 1) * C

    mask = b_idx < B
    out_ptrs = out + offset
    out_vals = tl.load(out_ptrs, mask=mask)
    out_indices_ptrs = out_indices + offset
    out_indices = tl.load(out_indices_ptrs, mask=mask)

    if pid_b > 0:
        partial_min_ptrs = partial_min + last_part_offset
        last_part_min_via_min = tl.load(partial_min_ptrs)
        partial_min_index_ptrs = partial_min_indices + last_part_offset
        last_part_min_index_via_min = tl.load(partial_min_index_ptrs)

        final_vals = tl.minimum(out_vals, last_part_min_via_min)
        final_indices = tl.where(
            out_vals <= last_part_min_via_min,
            out_indices,
            last_part_min_index_via_min,
        )
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)
        tl.store(out_indices_ptrs, final_indices, mask=mask)


@triton.jit
def get_dtype_max(dtype):
    dtype_ = dtype.value
    if dtype_.is_floating():
        value: tl.constexpr = float("inf")
        return value
    if dtype_.is_int_signed():
        width: tl.constexpr = dtype_.int_bitwidth
        value: tl.constexpr = 2 ** (width - 1) - 1
        return value
    if dtype_.is_int_unsigned():
        width: tl.constexpr = dtype_.int_bitwidth
        value: tl.constexpr = 2**width - 1
        return value


@triton.jit
def promote_to_tensor(x):
    return x + tl.zeros((1,), tl.int1)


@triton.jit
def is_floating(x):
    return promote_to_tensor(x).dtype.is_floating()


@triton.jit
def minimum_with_index_tie_break_right(a_value, a_index, b_value, b_index):
    mask = a_value < b_value
    equal = a_value == b_value
    if is_floating(a_value):
        a_isnan = a_value != a_value
        b_isnan = b_value != b_value
        mask |= a_isnan and not b_isnan
        equal |= a_isnan and b_isnan

    mask |= equal & (a_index > b_index)
    return tl.where(mask, a_value, b_value), tl.where(mask, a_index, b_index)


@triton.jit
def tl_cummin(input, index, axis=0):
    return tl.associative_scan((input, index), axis, minimum_with_index_tie_break_right)


@triton.jit
def tl_min_tie_break_right(input, index, axis=None, keep_dims=False):
    return tl.reduce(
        (input, index),
        axis,
        minimum_with_index_tie_break_right,
        keep_dims=keep_dims,
    )


@triton.jit
def scan_part_min_abc_kernel(
    inp,
    out,
    in_indices,
    out_indices,
    partial_min,
    partial_min_indices,
    B,
    C,
    part_num,
    NEED_PARTIAL: tl.constexpr,
    USE_OUT_INDICES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_a = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    a_idx = pid_a
    b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c_idx = pid_c

    offset = a_idx * B * C + b_idx * C + c_idx
    base_part_offset = a_idx * part_num * C + c_idx
    part_offset = base_part_offset + pid_b * C

    mask = b_idx < B
    inp_ptrs = inp + offset
    max_value = get_dtype_max(inp.type.element_ty)
    inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)

    if tl.constexpr(
        inp_vals.dtype.is_int64()
        or inp_vals.dtype.is_uint64()
        or inp_vals.dtype.is_fp64()
    ):
        inp_vals = inp_vals
    elif tl.constexpr(inp_vals.dtype.is_int()):
        inp_vals = inp_vals.to(tl.int32)
    else:
        inp_vals = inp_vals.to(tl.float32)

    if tl.constexpr(USE_OUT_INDICES):
        in_indices_ptrs = out_indices + offset
        in_indices_vals = tl.load(in_indices_ptrs, mask=mask)
    else:
        in_indices_vals = b_idx

    result, cummin_indices = tl_cummin(inp_vals, in_indices_vals, axis=0)

    if tl.constexpr(NEED_PARTIAL):
        part_min_via_min, part_min_indices_via_min = tl_min_tie_break_right(
            inp_vals, in_indices_vals, axis=0
        )

    out_ptrs = out + offset
    tl.store(out_ptrs, result, mask=mask)

    out_indices_ptrs = out_indices + offset
    tl.store(out_indices_ptrs, cummin_indices, mask=mask)

    if tl.constexpr(NEED_PARTIAL):
        partial_min_ptrs = partial_min + part_offset
        tl.store(partial_min_ptrs, part_min_via_min)

        partial_min_indices_ptrs = partial_min_indices + part_offset
        tl.store(partial_min_indices_ptrs, part_min_indices_via_min)


def scan_then_fan(
    inp,
    out,
    out_indices,
    A,
    B,
    C,
    dtype,
    use_out_indices=False,
):
    BLOCK_SIZE = 1024
    if B <= 1024 * 4:
        BLOCK_SIZE = triton.next_power_of_2(B)
    part_num = math.ceil(B / BLOCK_SIZE)
    need_partial = True if part_num >= 2 else False
    if need_partial:
        partial_min = torch.empty(A, part_num, C, dtype=dtype, device=inp.device)
        partial_min_indices = torch.empty(
            A, part_num, C, dtype=torch.int64, device=inp.device
        )
    else:
        partial_min = None
        partial_min_indices = None

    grid = (A, part_num, C)
    scan_part_min_abc_kernel[grid](
        inp,
        out,
        out_indices,
        out_indices,
        partial_min,
        partial_min_indices,
        B,
        C,
        part_num,
        BLOCK_SIZE=BLOCK_SIZE,
        NEED_PARTIAL=need_partial,
        USE_OUT_INDICES=use_out_indices,
    )

    if part_num >= 2:
        scan_then_fan(
            partial_min,
            partial_min,
            partial_min_indices,
            A,
            part_num,
            C,
            dtype,
            use_out_indices=True,
        )
        add_base_min_abc_kernel[grid](
            out,
            out_indices,
            partial_min,
            partial_min_indices,
            B,
            C,
            part_num,
            BLOCK_SIZE=BLOCK_SIZE,
        )


@triton.jit
def add_base_min_kernel(
    out,
    out_indices,
    partial_min,
    partial_min_indices,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    out_ptrs = out + offset
    out_indices_ptrs = out_indices + offset
    out_vals = tl.load(out_ptrs, mask=mask)
    out_indices = tl.load(out_indices_ptrs, mask=mask)

    if pid > 0:
        partial_min_ptrs = partial_min + pid - 1
        last_part_min_via_min = tl.load(partial_min_ptrs)
        partial_min_indices_ptrs = partial_min_indices + pid - 1
        last_part_min_index_via_min = tl.load(partial_min_indices_ptrs)

        final_vals = tl.minimum(out_vals, last_part_min_via_min)
        final_indices = tl.where(
            out_vals <= last_part_min_via_min,
            out_indices,
            last_part_min_index_via_min,
        )
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)
        tl.store(out_indices_ptrs, final_indices, mask=mask)


@triton.jit
def scan_part_min_kernel(
    inp,
    out,
    in_indices,
    out_indices,
    partial_min,
    partial_min_indices,
    n_elements,
    NEED_PARTIAL: tl.constexpr,
    USE_OUT_INDICES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    max_value = get_dtype_max(inp.type.element_ty)
    inp_ptrs = inp + offset
    inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)

    if tl.constexpr(
        inp_vals.dtype.is_int64()
        or inp_vals.dtype.is_uint64()
        or inp_vals.dtype.is_fp64()
    ):
        inp_vals = inp_vals
    elif tl.constexpr(inp_vals.dtype.is_int()):
        inp_vals = inp_vals.to(tl.int32)
    else:
        inp_vals = inp_vals.to(tl.float32)

    if tl.constexpr(USE_OUT_INDICES):
        in_indices_ptrs = out_indices + offset
        in_indices_vals = tl.load(in_indices_ptrs, mask=mask)
    else:
        in_indices_vals = offset

    result, cummin_indices = tl_cummin(inp_vals, in_indices_vals, axis=0)

    if tl.constexpr(NEED_PARTIAL):
        part_min_via_min, part_min_indices_via_min = tl_min_tie_break_right(
            inp_vals, in_indices_vals, axis=0
        )

    out_ptrs = out + offset
    tl.store(out_ptrs, result, mask=mask)

    out_indices_ptrs = out_indices + offset
    tl.store(out_indices_ptrs, cummin_indices, mask=mask)

    if tl.constexpr(NEED_PARTIAL):
        partial_min_ptrs = partial_min + pid
        tl.store(partial_min_ptrs, part_min_via_min)

        partial_min_indices_ptrs = partial_min_indices + pid
        tl.store(partial_min_indices_ptrs, part_min_indices_via_min)


def scan_then_fan_col(inp, out, out_indices, n_ele, dtype, use_out_indices=False):
    BLOCK_SIZE = 1024
    if n_ele <= 1024 * 4:
        BLOCK_SIZE = triton.next_power_of_2(n_ele)
    part_num = math.ceil(n_ele / BLOCK_SIZE)
    need_partial = True if part_num >= 2 else False
    if need_partial:
        partial_min = torch.empty(part_num, dtype=dtype, device=inp.device)
        partial_min_indices = torch.empty(
            part_num, dtype=torch.int64, device=inp.device
        )
    else:
        partial_min = None
        partial_min_indices = None

    grid = (part_num,)
    scan_part_min_kernel[grid](
        inp,
        out,
        out_indices,
        out_indices,
        partial_min,
        partial_min_indices,
        n_ele,
        BLOCK_SIZE=BLOCK_SIZE,
        NEED_PARTIAL=need_partial,
        USE_OUT_INDICES=use_out_indices,
    )

    if part_num >= 2:
        scan_then_fan_col(
            partial_min,
            partial_min,
            partial_min_indices,
            part_num,
            dtype,
            use_out_indices=True,
        )
        add_base_min_kernel[grid](
            out,
            out_indices,
            partial_min,
            partial_min_indices,
            n_ele,
            BLOCK_SIZE=BLOCK_SIZE,
        )


@triton.jit
def scan_part_min_abc_loop_kernel(
    inp,
    out,
    out_indices,
    B,
    C,
    loop_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid_a = tl.program_id(0)
    pid_c = tl.program_id(1)

    a_idx = pid_a
    c_idx = pid_c
    t_idx = tl.arange(0, BLOCK_SIZE)
    ac_offset = a_idx * B * C + c_idx

    max_value = get_dtype_max(inp.type.element_ty)

    if tl.constexpr(inp.type.element_ty.is_fp16() or inp.type.element_ty.is_bf16()):
        compute_dtype = tl.float32
    elif tl.constexpr(inp.type.element_ty.is_int8() or inp.type.element_ty.is_int16()):
        compute_dtype = tl.int32
    else:
        compute_dtype = inp.type.element_ty

    prev_min_val = tl.full([], max_value, dtype=compute_dtype)
    prev_min_val_idx = tl.full([], 0, dtype=tl.int64)
    last_mask = t_idx == (BLOCK_SIZE - 1)

    for l_idx in range(loop_num):
        b_idx = l_idx * BLOCK_SIZE + t_idx
        mask = b_idx < B
        offset = ac_offset + b_idx * C

        inp_vals = tl.load(inp + offset, mask=mask, other=max_value)
        if tl.constexpr(compute_dtype != inp.type.element_ty):
            vals = inp_vals.to(compute_dtype)
        else:
            vals = inp_vals
        idxs = b_idx

        result, cummin_indices = tl_cummin(vals, idxs, axis=0)

        prev_min_val_b = tl.broadcast_to(prev_min_val, (BLOCK_SIZE,))
        prev_min_val_idx_b = tl.broadcast_to(prev_min_val_idx, (BLOCK_SIZE,))

        if tl.constexpr(compute_dtype.is_floating()):
            prev_is_nan = prev_min_val != prev_min_val
            result_is_nan = result != result
            prev_nan_mask = tl.broadcast_to(prev_is_nan, (BLOCK_SIZE,))
            use_result = result_is_nan | (~prev_nan_mask & (result <= prev_min_val_b))
        else:
            use_result = result <= prev_min_val_b

        final_vals = tl.where(use_result, result, prev_min_val_b)
        final_indices = tl.where(use_result, cummin_indices, prev_min_val_idx_b)

        prev_min_val = tl.sum(tl.where(last_mask, final_vals, 0), axis=0)
        prev_min_val_idx = tl.sum(tl.where(last_mask, final_indices, 0), axis=0)

        tl.store(out + offset, final_vals.to(out.type.element_ty), mask=mask)
        tl.store(out_indices + offset, final_indices, mask=mask)


def scan_then_fan_loop(inp, out, out_indices, A, B, C, dtype):
    BLOCK_SIZE = 1024
    if B < 1024 * 4:
        BLOCK_SIZE = triton.next_power_of_2(B)
    loop_num = math.ceil(B / BLOCK_SIZE)

    grid = (A, C)
    scan_part_min_abc_loop_kernel[grid](
        inp,
        out,
        out_indices,
        B,
        C,
        loop_num,
        BLOCK_SIZE=BLOCK_SIZE,
    )


def _cummin_helper(
    input: torch.Tensor,
    values: torch.Tensor,
    indices: torch.Tensor,
    dim: int,
) -> None:
    assert dim >= -input.ndim and dim < input.ndim, "Invalid dim"
    shape = input.shape
    dim = dim % input.ndim
    M = 1
    N = shape[dim]
    for i in range(dim):
        M *= shape[i]
    input = input.contiguous()
    K = input.numel() // M // N

    compute_dtype = values.dtype
    if input.dtype == torch.float16 or input.dtype == torch.bfloat16:
        compute_dtype = torch.float32

    # Fast path: write the scan result directly into the caller-provided
    # contiguous buffers to avoid an extra allocation + copy.
    if (
        values.is_contiguous()
        and indices.is_contiguous()
        and values.dtype == input.dtype
    ):
        out = values
        out_indices = indices
        if M == 1 and K == 1:
            scan_then_fan_col(input, out, out_indices, N, compute_dtype)
        elif M * K <= 16:
            scan_then_fan(input, out, out_indices, M, N, K, compute_dtype)
        else:
            scan_then_fan_loop(input, out, out_indices, M, N, K, compute_dtype)
        return None

    # General path: compute into freshly allocated contiguous tensors (so the
    # scan kernels, which assume contiguous storage, work for any caller-
    # provided out layout/dtype), then write the results back.
    out = torch.empty_like(input, dtype=values.dtype)
    out_indices = torch.empty_like(input, dtype=torch.int64)

    if M == 1 and K == 1:
        scan_then_fan_col(input, out, out_indices, N, compute_dtype)
    elif M * K <= 16:
        scan_then_fan(input, out, out_indices, M, N, K, compute_dtype)
    else:
        scan_then_fan_loop(input, out, out_indices, M, N, K, compute_dtype)

    _write_back(out, values)
    _write_back(out_indices, indices)

    return None


def run_into(fn, x, values, indices):
    fn(x, values, indices, 1)
    return values, indices


def bench__cummin_helper(rows):
    torch.manual_seed(99)
    x = torch.randn(rows, 128)
    v1 = torch.empty_like(x)
    v2 = torch.empty_like(x)
    i1 = torch.empty_like(x, dtype=torch.int64)
    i2 = torch.empty_like(i1)
    return benchmark.compare_providers(
        f"_cummin_helper(rows={rows})",
        {
            "torch": lambda: run_into(torch.ops.aten._cummin_helper, x, v2, i2),
            "triton-riscv": lambda: run_into(_cummin_helper, x, v1, i1),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [912372, 1167836, 1487166]:
        bench__cummin_helper(rows)
