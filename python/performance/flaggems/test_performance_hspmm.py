"""FlagGems CPU benchmark for hspmm; extracted from hspmm."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def hspmm_kernel(
    row_ptr,
    col_ptr,
    val_ptr,
    mat2_ptr,
    out_val_ptr,
    nnz,
    N,
    mat2_stride_0,
    mat2_stride_1,
    BLOCK_N: tl.constexpr,
):
    """
    Hybrid sparse-dense matrix multiply kernel.
    Each program processes one nnz entry: loads val[pid] and mat2[col[pid], :],
    computes val[pid] * mat2[col[pid], :], and writes to out_val[pid, :].
    """
    pid = tl.program_id(0)
    if pid >= nnz:
        return

    # Load the scalar value and column index for this nnz entry
    val_scalar = tl.load(val_ptr + pid)
    col_idx = tl.load(col_ptr + pid)

    # Compute the base pointer for mat2[col_idx, :]
    mat2_row_ptr = mat2_ptr + col_idx * mat2_stride_0

    # Process N in blocks of BLOCK_N
    for n_start in range(0, N, BLOCK_N):
        n_offsets = n_start + tl.arange(0, BLOCK_N)
        mask = n_offsets < N

        # Load mat2[col_idx, n_start:n_start+BLOCK_N]
        mat2_vals = tl.load(
            mat2_row_ptr + n_offsets * mat2_stride_1,
            mask=mask,
            other=0.0,
        )

        # Compute val_scalar * mat2_vals
        result = val_scalar * mat2_vals

        # Store to out_val[pid, n_start:n_start+BLOCK_N]
        out_ptr = out_val_ptr + pid * N + n_offsets
        tl.store(out_ptr, result, mask=mask)


def hspmm(mat1: torch.Tensor, mat2: torch.Tensor) -> torch.Tensor:
    """
    Hybrid sparse-dense matrix multiply: mat1 (sparse COO) @ mat2 (dense).

    Args:
        mat1: Sparse COO tensor of shape (M, K)
        mat2: Dense tensor of shape (K, N)

    Returns:
        Sparse COO tensor of shape (M, N), uncoalesced (one entry per input nnz)
    """
    if mat1.layout != torch.sparse_coo:
        raise ValueError(f"hspmm: mat1 must be sparse COO, got {mat1.layout}")
    if not mat2.is_contiguous():
        mat2 = mat2.contiguous()

    M, K = mat1.shape
    K2, N = mat2.shape
    if K != K2:
        raise ValueError(f"hspmm: mat1.shape[1]={K} must match mat2.shape[0]={K2}")

    # Extract COO components
    indices = mat1._indices()
    values = mat1._values()
    nnz = mat1._nnz()

    if nnz == 0:
        # Empty sparse tensor: return empty result
        out_indices = torch.zeros((1, 0), dtype=torch.long, device=mat1.device)
        out_values = torch.zeros((0, N), dtype=mat2.dtype, device=mat2.device)
        return torch.sparse_coo_tensor(
            out_indices, out_values, (M, N), dtype=mat2.dtype, device=mat2.device
        )

    # For COO, indices has shape (2, nnz) or (ndim, nnz)
    # We need row and col indices
    if indices.dim() == 1:
        # 1D sparse tensor edge case
        row_indices = torch.zeros(nnz, dtype=torch.long, device=mat1.device)
        col_indices = indices
    else:
        row_indices = indices[0].contiguous()
        col_indices = indices[1].contiguous()

    # Allocate output values: shape (nnz, N)
    out_values = torch.empty((nnz, N), dtype=mat2.dtype, device=mat2.device)

    # Launch kernel: one program per nnz entry
    BLOCK_N = min(triton.next_power_of_2(N), 1024)
    grid = (nnz,)

    hspmm_kernel[grid](
        row_indices,
        col_indices,
        values,
        mat2,
        out_values,
        nnz,
        N,
        mat2.stride(0),
        mat2.stride(1),
        BLOCK_N=BLOCK_N,
    )

    # Construct output sparse COO tensor: indices are just the row indices
    # (uncoalesced, following CUDA aten::hspmm behavior)
    out_indices = row_indices.unsqueeze(0)

    return torch.sparse_coo_tensor(
        out_indices, out_values, (M, N), dtype=mat2.dtype, device=mat2.device
    )


def _make_csr(rows, cols, degree):
    # Sorted, distinct column indices in every row, with the pattern shifted
    # between rows to spread the reads across the right operand.
    crow = torch.arange(rows + 1, dtype=torch.int64) * degree
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    offsets = torch.arange(degree, dtype=torch.int64) * 17
    indices = ((row * 13 + offsets) % cols).sort(dim=1).values
    values = torch.randint(1, 4, (rows * degree,), dtype=torch.float32)
    return torch.sparse_csr_tensor(crow, indices.reshape(-1), values, size=(rows, cols))


def bench_hspmm(m, k, n):
    a = _make_csr(m, k, 1).to_sparse_coo().coalesce()
    b = torch.randn(k, n, dtype=torch.float32)
    benchmark.compare_providers(
        f"hspmm(m={m}, k={k}, n={n})",
        {
            "torch": lambda: torch.hspmm(a, b),
            "triton-riscv": lambda: hspmm(a, b),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (131072, 65536, 1024),
        (196608, 32768, 768),
        (65536, 32768, 2048),
    ]:
        bench_hspmm(*shape)
