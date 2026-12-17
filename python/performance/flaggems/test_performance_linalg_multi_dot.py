"""FlagGems CPU benchmark for linalg_multi_dot; extracted from linalg_multi_dot."""

import sys
from pathlib import Path
import triton
import triton.language as tl
import torch
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _validate_and_prepare(tensors):
    num_tensors = len(tensors)
    if num_tensors < 2:
        raise RuntimeError(
            f"multi_dot(): expected at least 2 tensors but got {num_tensors}"
        )

    arrays = list(tensors)
    first = arrays[0]
    last = arrays[-1]
    if first.ndim not in (1, 2):
        raise RuntimeError(
            f"multi_dot(): the first tensor must be 1D or 2D but got {first.ndim}D"
        )
    if last.ndim not in (1, 2):
        raise RuntimeError(
            f"multi_dot(): the last tensor must be 1D or 2D but got {last.ndim}D"
        )

    for index, tensor in enumerate(arrays[1:-1], 1):
        if tensor.ndim != 2:
            raise RuntimeError(
                f"multi_dot(): tensor {index} must be 2D but got {tensor.ndim}D"
            )

    for index, tensor in enumerate(arrays[1:], 1):
        if tensor.dtype != first.dtype:
            raise RuntimeError(
                "multi_dot(): all tensors must have be the same dtype but "
                f"tensor 0 is {first.dtype} and tensor {index} {tensor.dtype}"
            )
        if tensor.device != first.device:
            raise RuntimeError(
                "multi_dot(): all tensors must be on the same device but "
                f"tensor 0 is on {first.device} and tensor {index} is on "
                f"{tensor.device}"
            )

    first_was_1d = first.ndim == 1
    last_was_1d = last.ndim == 1
    if first_was_1d:
        arrays[0] = first.unsqueeze(0)
    if last_was_1d:
        arrays[-1] = last.unsqueeze(1)

    for index in range(num_tensors - 1):
        if arrays[index].shape[1] != arrays[index + 1].shape[0]:
            raise RuntimeError(
                f"multi_dot(): tensors {index} and {index + 1} with shapes "
                f"{list(tensors[index].shape)} and {list(tensors[index + 1].shape)} "
                "cannot be multiplied"
            )

    output_shape = [arrays[0].shape[0], arrays[-1].shape[1]]
    if first_was_1d:
        output_shape.pop(0)
    if last_was_1d:
        output_shape.pop(-1)
    return arrays, tuple(output_shape)


def _matrix_chain_order(arrays):
    num_tensors = len(arrays)
    dimensions = [arrays[0].shape[0]] + [array.shape[1] for array in arrays]
    costs = [[0] * num_tensors for _ in range(num_tensors)]
    splits = [[0] * num_tensors for _ in range(num_tensors)]

    for chain_length in range(2, num_tensors + 1):
        for start in range(num_tensors - chain_length + 1):
            end = start + chain_length - 1
            best_cost = None
            for split in range(start, end):
                cost = (
                    costs[start][split]
                    + costs[split + 1][end]
                    + dimensions[start] * dimensions[split + 1] * dimensions[end + 1]
                )
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    splits[start][end] = split
            costs[start][end] = best_cost
    return splits


@triton.jit
def _multi_dot_mm_kernel(
    left,
    right,
    output,
    rows,
    columns,
    inner,
    stride_lm,
    stride_lk,
    stride_rk,
    stride_rn,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(columns, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)

    accumulator = tl.zeros(
        (BLOCK_M, BLOCK_N), dtype=tl.float64 if IS_FP64 else tl.float32
    )
    for start_k in range(0, tl.cdiv(inner, BLOCK_K)):
        current_k = start_k * BLOCK_K + offsets_k
        left_values = tl.load(
            left + offsets_m[:, None] * stride_lm + current_k[None, :] * stride_lk,
            mask=(offsets_m[:, None] < rows) & (current_k[None, :] < inner),
            other=0.0,
        )
        right_values = tl.load(
            right + current_k[:, None] * stride_rk + offsets_n[None, :] * stride_rn,
            mask=(current_k[:, None] < inner) & (offsets_n[None, :] < columns),
            other=0.0,
        )
        if IS_FP64:
            # fp64 tl.dot accumulates at ~fp32 precision on this backend;
            # fold one k at a time with exact fp64 products instead.
            for kk in tl.static_range(BLOCK_K):
                l_col = tl.sum(
                    tl.where(offsets_k[None, :] == kk, left_values, 0.0), axis=1
                )
                r_row = tl.sum(
                    tl.where(offsets_k[:, None] == kk, right_values, 0.0), axis=0
                )
                accumulator += l_col[:, None] * r_row[None, :]
        else:
            accumulator += tl.dot(left_values, right_values, allow_tf32=False)

    tl.store(
        output + offsets_m[:, None] * stride_om + offsets_n[None, :] * stride_on,
        accumulator.to(output.dtype.element_ty),
        mask=(offsets_m[:, None] < rows) & (offsets_n[None, :] < columns),
    )


def _matrix_multiply(left, right, out=None):
    """Multiply without TF32 so results match ATen's multi_dot precision."""
    rows, inner = left.shape
    columns = right.shape[1]
    if out is None:
        out = torch.empty((rows, columns), dtype=left.dtype, device=left.device)
    grid = (triton.cdiv(rows, 32) * triton.cdiv(columns, 32),)
    _multi_dot_mm_kernel[grid](
        left,
        right,
        out,
        rows,
        columns,
        inner,
        left.stride(0),
        left.stride(1),
        right.stride(0),
        right.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=32,
        BLOCK_N=32,
        BLOCK_K=32,
        IS_FP64=left.dtype == torch.float64,
        num_warps=4,
    )
    return out


def _multiply_chain(arrays, splits, start, end, out=None):
    if start == end:
        return arrays[start]

    split = splits[start][end]
    left = _multiply_chain(arrays, splits, start, split)
    right = _multiply_chain(arrays, splits, split + 1, end)
    if out is not None:
        return _matrix_multiply(left, right, out=out)
    return _matrix_multiply(left, right)


def _multiply_three(arrays, out=None):
    a, b, c = arrays
    rows, inner_ab = a.shape
    inner_bc, columns = c.shape
    left_cost = rows * inner_bc * (inner_ab + columns)
    right_cost = inner_ab * columns * (rows + inner_bc)

    if left_cost > right_cost:
        right = _matrix_multiply(b, c)
        return _matrix_multiply(a, right, out=out)

    left = _matrix_multiply(a, b)
    return _matrix_multiply(left, c, out=out)


def _multi_dot_impl(arrays, out=None):
    num_tensors = len(arrays)
    if num_tensors == 2:
        return _matrix_multiply(arrays[0], arrays[1], out=out)
    if num_tensors == 3:
        return _multiply_three(arrays, out=out)

    splits = _matrix_chain_order(arrays)
    return _multiply_chain(arrays, splits, 0, num_tensors - 1, out=out)


logger = logging.getLogger(__name__)


def linalg_multi_dot(tensors):
    logger.debug("GEMS LINALG_MULTI_DOT")
    arrays, output_shape = _validate_and_prepare(tensors)
    result = _multi_dot_impl(arrays)
    return result.view(output_shape)


def bench_linalg_multi_dot(dims):
    matrices = [
        torch.randn(left, right, dtype=torch.float32) / left**0.5
        for left, right in zip(dims, dims[1:])
    ]
    benchmark.compare_providers(
        f"linalg_multi_dot(dims={dims})",
        {
            "torch": lambda: torch.linalg.multi_dot(matrices),
            "triton-riscv": lambda: linalg_multi_dot(matrices),
        },
        rtol=1e-3,
        atol=1e-4,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        ((4096, 5120, 4096),),
        ((4096, 3072, 4096, 3072),),
        ((3328, 3328, 3328, 3328, 3328),),
    ]:
        bench_linalg_multi_dot(*shape)
