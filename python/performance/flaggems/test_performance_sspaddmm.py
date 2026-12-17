"""FlagGems CPU benchmark for sspaddmm; extracted from sspaddmm."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit(do_not_specialize=["alpha"])
def _sspaddmm_row_kernel(
    row_start_ptr,  # [R] start offset of each active row in mat1 nnz
    row_end_ptr,  # [R] end offset of each active row in mat1 nnz
    col_ptr,  # [nnz1] column indices of mat1 nonzeros (i.e. k index)
    val_ptr,  # [nnz1] values of mat1 nonzeros
    mat2_ptr,  # [K, N] dense matrix
    out_ptr,  # [R, N] dense result (alpha * mat1 @ mat2 over active rows)
    alpha,
    N,
    stride_mat2_k,
    stride_mat2_n,
    IS_FP64: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    row_start = tl.load(row_start_ptr + pid_r).to(tl.int64)
    row_end = tl.load(row_end_ptr + pid_r).to(tl.int64)

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_N,), dtype=acc_dtype)

    for e in range(row_start, row_end):
        k = tl.load(col_ptr + e).to(tl.int64)
        v = tl.load(val_ptr + e).to(acc_dtype)
        m2 = tl.load(
            mat2_ptr + k * stride_mat2_k + offs_n * stride_mat2_n,
            mask=mask_n,
            other=0.0,
        ).to(acc_dtype)
        acc += v * m2

    acc = acc * alpha.to(acc_dtype)
    out_base = out_ptr + pid_r.to(tl.int64) * N + offs_n
    tl.store(out_base, acc, mask=mask_n)


def _sspaddmm_impl(input, mat1, mat2, beta=1.0, alpha=1.0, out=None):
    assert input.is_sparse, "sspaddmm: input must be a sparse COO tensor"
    assert mat1.is_sparse, "sspaddmm: mat1 must be a sparse COO tensor"
    assert not mat2.is_sparse, "sspaddmm: mat2 must be a dense tensor"

    input = input.coalesce()
    mat1 = mat1.coalesce()

    n = mat1.shape[0]
    N = mat2.shape[1]
    dtype = input.dtype
    device = input.device

    # Keep the whole reduce/accumulate pipeline in a wider dtype for low
    # precision inputs, casting back to `dtype` only at the very end. This avoids
    # near-cancellation error when beta*input and alpha*mm overlap at an index.
    is_low_prec = dtype in (torch.float16, torch.bfloat16)
    acc_dtype = torch.float32 if is_low_prec else dtype

    mat2_c = mat2.contiguous()

    mat1_indices = mat1.indices()
    mat1_rows = mat1_indices[0]
    mat1_cols = mat1_indices[1].contiguous()
    mat1_vals = mat1.values().contiguous()

    # Group mat1 nonzeros by row. Coalesced COO is sorted row-major, so rows
    # are already in non-decreasing order.
    if mat1_rows.numel() == 0:
        active_rows = mat1_rows.new_empty((0,))
        counts = mat1_rows.new_empty((0,))
    else:
        active_rows, counts = torch.unique_consecutive(mat1_rows, return_counts=True)
    R = active_rows.numel()

    if R > 0:
        row_end = counts.cumsum(0)
        row_start = row_end - counts
        row_start = row_start.to(torch.int64).contiguous()
        row_end = row_end.to(torch.int64).contiguous()

        dense = torch.empty((R, N), dtype=acc_dtype, device=device)

        BLOCK_N = min(triton.next_power_of_2(N), 1024) if N > 0 else 1
        grid = (R, triton.cdiv(N, BLOCK_N) if N > 0 else 1)

        _sspaddmm_row_kernel[grid](
            row_start,
            row_end,
            mat1_cols,
            mat1_vals,
            mat2_c,
            dense,
            alpha,
            N,
            mat2_c.stride(0),
            mat2_c.stride(1),
            IS_FP64=dtype == torch.float64,
            BLOCK_N=BLOCK_N,
        )

        # Build indices for the mm contribution: every (active_row, col) pair.
        row_idx = active_rows.to(torch.int64).repeat_interleave(N)
        col_idx = torch.arange(N, device=device, dtype=torch.int64).repeat(R)
        mm_indices = torch.stack([row_idx, col_idx], dim=0)
        mm_values = dense.reshape(-1)
    else:
        mm_indices = torch.empty((2, 0), dtype=torch.int64, device=device)
        mm_values = torch.empty((0,), dtype=acc_dtype, device=device)

    # beta * input contribution, scaled in the wider accumulation dtype.
    input_indices = input.indices().to(torch.int64)
    input_values = input.values().to(acc_dtype)
    beta_values = input_values * beta if beta != 1.0 else input_values

    out_indices = torch.cat([input_indices, mm_indices], dim=1)
    out_values = torch.cat([beta_values, mm_values], dim=0)

    result = torch.sparse_coo_tensor(
        out_indices, out_values, size=(n, N), dtype=acc_dtype, device=device
    ).coalesce()
    if acc_dtype != dtype:
        result = torch.sparse_coo_tensor(
            result.indices(),
            result.values().to(dtype),
            size=(n, N),
            dtype=dtype,
            device=device,
        ).coalesce()

    if out is not None:
        out.copy_(result)
        return out
    return result


logger = logging.getLogger(__name__)


def sspaddmm(input, mat1, mat2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS SSPADDMM")
    return _sspaddmm_impl(input, mat1, mat2, beta=beta, alpha=alpha)


def _make_csr(rows, cols, degree):
    # Sorted, distinct column indices in every row, with the pattern shifted
    # between rows to spread the reads across the right operand.
    crow = torch.arange(rows + 1, dtype=torch.int64) * degree
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    offsets = torch.arange(degree, dtype=torch.int64) * 17
    indices = ((row * 13 + offsets) % cols).sort(dim=1).values
    values = torch.randint(1, 4, (rows * degree,), dtype=torch.float32)
    return torch.sparse_csr_tensor(crow, indices.reshape(-1), values, size=(rows, cols))


def bench_sspaddmm(m, k, n, degree):
    bias = _make_csr(m, n, 1).to_sparse_coo().coalesce()
    a = _make_csr(m, k, degree).to_sparse_coo().coalesce()
    b = torch.randint(-2, 3, (k, n), dtype=torch.float32)

    def check_sparse(actual, expected):
        # Native COO may hold separate addend and product entries at one index.
        torch.testing.assert_close(
            actual.coalesce(), expected.coalesce(), rtol=0, atol=0
        )

    benchmark.compare_providers(
        f"sspaddmm(m={m}, k={k}, n={n}, degree={degree})",
        {
            "torch": lambda: torch.sspaddmm(bias, a, b),
            "triton-riscv": lambda: sspaddmm(bias, a, b),
        },
        check=check_sparse,
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (32768, 8192, 256, 32),
        (24576, 16384, 512, 64),
        (49152, 4096, 192, 128),
    ]:
        bench_sspaddmm(*shape)
