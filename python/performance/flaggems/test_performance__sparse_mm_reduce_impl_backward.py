"""FlagGems CPU benchmark for _sparse_mm_reduce_impl_backward; extracted from _sparse_mm_reduce_impl_backward."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_REDUCE_CODES = {
    "sum": 0,
    "mean": 1,
    "amax": 2,
    "amin": 3,
    "max": 2,
    "min": 3,
}


def _to_csr(sparse):
    # aten implements this backward for CSR only (the op is registered on
    # SPARSE_CSR_DISPATCH_KEY and aten itself rejects the other layouts).
    if sparse.layout == torch.sparse_csr:
        return sparse
    raise RuntimeError(
        f"_sparse_mm_reduce_impl_backward: Expected self to have a sparse CSR "
        f"layout, but got {sparse.layout}"
    )


_SPARSE_MM_REDUCE_IMPL_BWD_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


@triton.jit
def _sparse_mm_reduce_impl_bwd_amax_kernel(
    arg_ptr,
    stride_arg_m,
    stride_arg_n,
    col_ptr,
    val_ptr,
    weight_ptr,
    grad_out_ptr,
    grad_val_ptr,
    grad_other_ptr,
    N,
    nnz,
    stride_weight_k,
    stride_weight_n,
    stride_go_m,
    stride_go_n,
    stride_gother_k,
    stride_gother_n,
    IS_FP64: tl.constexpr,
    HAS_VAL: tl.constexpr,
    HAS_OTHER: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per (row, column block) for amax/amin.

    The gradient flows only through the entries referenced by ``arg_out``:
    grad_val[arg[r, n]] += weight[col[arg], n] * grad_out[r, n] and
    grad_other[col[arg], n] += val[arg] * grad_out[r, n].  Entries never
    selected keep zero, and ``arg_out == nnz`` (a row with no stored
    entries) selects nothing.  ``HAS_VAL``/``HAS_OTHER`` drop the atomic for
    outputs that ``output_mask`` disabled (a disabled output has no buffer
    to pass).
    """
    row = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    rn64 = rn.to(tl.int64)
    arg = tl.load(
        arg_ptr + row64 * stride_arg_m + rn64 * stride_arg_n,
        mask=rmask,
        other=0,
    ).to(tl.int64)
    sel = rmask & (arg < nnz)
    e = tl.where(sel, arg, 0)
    c = tl.load(col_ptr + e, mask=sel, other=0).to(tl.int64)
    # Like sum/mean, upcast before the multiply: fp16/bf16 products must not
    # be formed in the input dtype (the accumulators are fp32/fp64 anyway).
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    v = tl.load(val_ptr + e, mask=sel, other=0.0).to(acc_dtype)
    g = tl.load(
        grad_out_ptr + row64 * stride_go_m + rn64 * stride_go_n, mask=rmask, other=0.0
    ).to(acc_dtype)
    wv = tl.load(
        weight_ptr + c * stride_weight_k + rn64 * stride_weight_n, mask=sel, other=0.0
    ).to(acc_dtype)
    if HAS_VAL:
        tl.atomic_add(
            grad_val_ptr + e,
            (wv * g).to(grad_val_ptr.dtype.element_ty),
            mask=sel,
        )
    if HAS_OTHER:
        # Use the accumulator's row stride too: hard-coding ``c * N`` breaks
        # column-major / non-contiguous accumulators.
        tl.atomic_add(
            grad_other_ptr + c * stride_gother_k + rn64 * stride_gother_n,
            (v * g).to(grad_other_ptr.dtype.element_ty),
            mask=sel,
        )


@triton.jit
def _row_of_entry(crow_ptr, e, M):
    """Binary-search the CSR row pointer for the row owning entry ``e``.

    Doing this on device removes the per-call native ``repeat_interleave``
    that would otherwise build a full COO row index array of length ``nnz``
    on every invocation.
    """
    # Upper-bound search: find the first row whose start is past ``e``; the
    # owning row is one before it (crow[0] == 0 <= e for every stored entry).
    lo = tl.zeros((), dtype=tl.int32)
    hi = M
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(crow_ptr + mid).to(tl.int64) <= e:
            lo = mid + 1
        else:
            hi = mid
    return (lo - 1).to(tl.int64)


@triton.jit
def _sparse_mm_reduce_impl_bwd_val_kernel(
    crow_ptr,
    col_ptr,
    weight_ptr,
    grad_out_ptr,
    grad_val_ptr,
    N,
    M,
    stride_weight_k,
    stride_weight_n,
    stride_go_m,
    stride_go_n,
    IS_FP64: tl.constexpr,
    IS_MEAN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per nnz entry.

    grad_val[e] = dot(weight[col[e], :], grad_out[row(e), :]), divided by the
    row's stored nnz for ``mean``.  ``row`` comes from an on-device binary
    search over ``crow`` so no O(nnz) row index array is materialised.
    """
    e = tl.program_id(0).to(tl.int64)
    row = _row_of_entry(crow_ptr, e, M)
    col = tl.load(col_ptr + e).to(tl.int64)
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_N,), dtype=acc_dtype)
    for n_start in range(0, N, BLOCK_N):
        noff = (n_start + tl.arange(0, BLOCK_N)).to(tl.int64)
        nmask = noff < N
        w = tl.load(
            weight_ptr + col * stride_weight_k + noff * stride_weight_n,
            mask=nmask,
            other=0.0,
        ).to(acc_dtype)
        g = tl.load(
            grad_out_ptr + row * stride_go_m + noff * stride_go_n,
            mask=nmask,
            other=0.0,
        ).to(acc_dtype)
        # Masked lanes contribute zeros, so the vector accumulator folds the
        # full dot product across every N block deterministically.
        acc += w * g
    val = tl.sum(acc, axis=0)
    if IS_MEAN:
        # The row-nnz division is applied once per entry, on the completed
        # dot product.
        start = tl.load(crow_ptr + row).to(acc_dtype)
        end = tl.load(crow_ptr + row + 1).to(acc_dtype)
        val = val / tl.maximum(end - start, 1.0)
    tl.store(grad_val_ptr + e, val.to(grad_val_ptr.dtype.element_ty))


@triton.jit
def _sparse_mm_reduce_impl_bwd_other_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    grad_out_ptr,
    grad_other_ptr,
    N,
    M,
    stride_go_m,
    stride_go_n,
    stride_gother_k,
    stride_gother_n,
    IS_FP64: tl.constexpr,
    IS_MEAN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per nnz entry: grad_other[col[e], :] += val[e] *
    grad_out[row(e), :] (row-divided by the row's stored nnz for ``mean``),
    accumulated with atomics because a column may repeat across entries."""
    e = tl.program_id(0).to(tl.int64)
    row = _row_of_entry(crow_ptr, e, M)
    col = tl.load(col_ptr + e).to(tl.int64)
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    v = tl.load(val_ptr + e).to(acc_dtype)
    if IS_MEAN:
        start = tl.load(crow_ptr + row).to(acc_dtype)
        end = tl.load(crow_ptr + row + 1).to(acc_dtype)
        v = v / tl.maximum(end - start, 1.0)
    for n_start in range(0, N, BLOCK_N):
        noff = (n_start + tl.arange(0, BLOCK_N)).to(tl.int64)
        nmask = noff < N
        g = tl.load(
            grad_out_ptr + row * stride_go_m + noff * stride_go_n,
            mask=nmask,
            other=0.0,
        ).to(acc_dtype)
        tl.atomic_add(
            grad_other_ptr + col * stride_gother_k + noff * stride_gother_n,
            (v * g).to(grad_other_ptr.dtype.element_ty),
            mask=nmask,
        )


def _sparse_mm_reduce_impl_backward(
    self, grad_out, weight, reduce="sum", arg_out=None, output_mask=None
):
    """Backward of ``aten::_sparse_mm_reduce_impl`` for CSR inputs."""
    if output_mask is None:
        output_mask = (True, True)
    mask0 = bool(output_mask[0])
    mask1 = bool(output_mask[1])

    if self.layout == torch.strided:
        raise NotImplementedError(
            f"Could not run '_sparse_mm_reduce_impl_backward' with arguments "
            f"from the '{self.layout}' backend. This could be because the "
            f"operator doesn't exist for this backend, or was omitted during "
            f"the selective/custom build process"
        )
    if grad_out.layout != torch.strided or weight.layout != torch.strided:
        raise RuntimeError(
            "_sparse_mm_reduce_impl_backward: Expected grad_out and weight to "
            "have strided layout"
        )
    if self.dim() != 2:
        raise RuntimeError(
            f"sparse_mm_reduce: expected self to be a 2-D tensor, got "
            f"{self.dim()}-D tensor."
        )
    if self.dense_dim() != 0:
        raise RuntimeError("sparse_mm_reduce: expected non-hybrid self tensor.")
    if grad_out.dim() != 2 or grad_out.shape[0] != self.shape[0]:
        raise RuntimeError(
            f"Expected a tensor of dimension 2 and tensor.size[0] == "
            f"{self.shape[0]} but got: dimension {grad_out.dim()} and "
            f"tensor.size[0] = {grad_out.shape[0]}"
        )
    if weight.dim() != 2 or weight.shape[0] != self.shape[1]:
        raise RuntimeError(
            f"Expected a tensor of dimension 2 and tensor.size[0] == "
            f"{self.shape[1]} but got: dimension {weight.dim()} and "
            f"tensor.size[0] = {weight.shape[0]}"
        )
    if grad_out.shape[1] != weight.shape[1]:
        raise RuntimeError(
            f"Expected a tensor of dimension 2 and tensor.size[1] == "
            f"{weight.shape[1]} but got: dimension {grad_out.dim()} and "
            f"tensor.size[1] = {grad_out.shape[1]}"
        )

    if reduce not in _REDUCE_CODES:
        raise RuntimeError(
            f"reduce argument must be either sum, prod, mean, amax or amin, "
            f"got {reduce}"
        )
    if reduce == "prod":
        raise RuntimeError(
            "sparse_mm_reduce: reduce type of prod has not been enabled."
        )

    csr = _to_csr(self)
    if csr.layout != torch.sparse_csr:
        raise RuntimeError(
            f"sparse_mm_reduce: expect self to be SparseCsr, got {csr.layout}"
        )

    if self.dtype not in _SPARSE_MM_REDUCE_IMPL_BWD_DTYPES:
        raise RuntimeError(f'"spmm_reduce_kernel" not implemented for {self.dtype!r}')
    if self.dtype != grad_out.dtype or self.dtype != weight.dtype:
        raise RuntimeError(
            f"Expected tensor for argument to have scalar type {self.dtype} "
            f"but got a different one"
        )

    M, K = csr.shape
    N = weight.shape[1]
    nnz = csr._nnz()

    if not mask0 and not mask1:
        return None, None

    crow = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()

    # Low-precision atomics accumulate at the destination dtype, which is
    # both inaccurate and order dependent; accumulate in fp32 (fp64 for
    # double) and narrow once at the end, matching aten's ``opmath_t``.
    atom_dtype = torch.float64 if val.dtype == torch.float64 else torch.float32
    val_acc = None
    other_acc = None
    if mask0:
        val_acc = torch.zeros(nnz, dtype=atom_dtype, device=val.device)
    if mask1:
        other_acc = torch.zeros((K, N), dtype=atom_dtype, device=weight.device)

    is_mean = reduce == "mean"
    is_fp64 = val.dtype == torch.float64

    if nnz == 0 or M == 0 or N == 0:
        # Nothing to accumulate: every stored entry stays zero, and empty
        # rows / gaps in grad_other keep zero too.
        grad_self = None
        grad_other = None
        if mask0:
            grad_self = torch.sparse_csr_tensor(
                crow,
                col,
                val_acc.to(val.dtype),
                size=(M, K),
                dtype=val.dtype,
                device=val.device,
            )
        if mask1:
            grad_other = other_acc.to(weight.dtype)
        return grad_self, grad_other

    block_n = min(triton.next_power_of_2(N), 1024)
    if reduce in ("sum", "mean"):
        if mask0:
            _sparse_mm_reduce_impl_bwd_val_kernel[(nnz,)](
                crow,
                col,
                weight,
                grad_out,
                val_acc,
                N,
                M,
                weight.stride(0),
                weight.stride(1),
                grad_out.stride(0),
                grad_out.stride(1),
                IS_FP64=is_fp64,
                IS_MEAN=is_mean,
                BLOCK_N=block_n,
            )
        if mask1:
            _sparse_mm_reduce_impl_bwd_other_kernel[(nnz,)](
                crow,
                col,
                val,
                grad_out,
                other_acc,
                N,
                M,
                grad_out.stride(0),
                grad_out.stride(1),
                other_acc.stride(0),
                other_acc.stride(1),
                IS_FP64=is_fp64,
                IS_MEAN=is_mean,
                BLOCK_N=block_n,
            )
    else:
        if arg_out is None:
            # aten refuses the same call: without the forward's arg indices
            # the amax/amin gradient cannot be routed to selected entries.
            raise RuntimeError(
                "sparse_mm_reduce: amax/amin backward requires the "
                "forward's arg_out indices"
            )
        # A disabled output has no buffer; pass a valid same-dtype tensor so
        # the kernel's pointer args stay well formed (HAS_* drops the
        # atomic, the dummy is never written).
        _sparse_mm_reduce_impl_bwd_amax_kernel[(M, triton.cdiv(N, block_n))](
            arg_out,
            arg_out.stride(0),
            arg_out.stride(1),
            col,
            val,
            weight,
            grad_out,
            val_acc if mask0 else grad_out,
            other_acc if mask1 else weight,
            N,
            nnz,
            weight.stride(0),
            weight.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            (other_acc if mask1 else weight).stride(0),
            (other_acc if mask1 else weight).stride(1),
            IS_FP64=is_fp64,
            HAS_VAL=mask0,
            HAS_OTHER=mask1,
            BLOCK_N=block_n,
        )

    grad_self = None
    grad_other = None
    # One narrowing pass at the end (O(nnz) / O(K*N) elements, once per
    # call), matching aten's accumulate-then-cast.
    if mask0:
        grad_self = torch.sparse_csr_tensor(
            crow,
            col,
            val_acc.to(val.dtype),
            size=(M, K),
            dtype=val.dtype,
            device=val.device,
        )
    if mask1:
        grad_other = other_acc.to(weight.dtype)
    return grad_self, grad_other


def _make_csr(rows, cols, degree):
    # Sorted, distinct column indices in every row, with the pattern shifted
    # between rows to spread the reads across the right operand.
    crow = torch.arange(rows + 1, dtype=torch.int64) * degree
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    offsets = torch.arange(degree, dtype=torch.int64) * 17
    indices = ((row * 13 + offsets) % cols).sort(dim=1).values
    values = torch.randint(1, 4, (rows * degree,), dtype=torch.float32)
    return torch.sparse_csr_tensor(crow, indices.reshape(-1), values, size=(rows, cols))


def bench__sparse_mm_reduce_impl_backward(rows, cols, degree, n):
    x = _make_csr(rows, cols, degree)
    w = torch.randint(-2, 3, (cols, n), dtype=torch.float32)
    grad = torch.randint(-2, 3, (rows, n), dtype=torch.float32)
    # The forward supplies the auxiliary arg tensor consumed by the native
    # backward; the sum reduction needs only its empty representation.
    _, arg = torch.ops.aten._sparse_mm_reduce_impl(x, w, "sum")
    mask = (True, True)
    benchmark.compare_providers(
        f"_sparse_mm_reduce_impl_backward(rows={rows}, cols={cols}, degree={degree}, n={n})",
        {
            "torch": lambda: torch.ops.aten._sparse_mm_reduce_impl_backward(
                x, grad, w, "sum", arg, mask
            ),
            "triton-riscv": lambda: _sparse_mm_reduce_impl_backward(
                x, grad, w, "sum", arg, mask
            ),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (49152, 32768, 96, 1024),
        (98304, 32768, 96, 512),
        (49152, 24576, 128, 768),
    ]:
        bench__sparse_mm_reduce_impl_backward(*shape)
