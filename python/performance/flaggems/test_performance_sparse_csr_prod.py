"""FlagGems CPU benchmark for sparse_csr_prod; extracted from sort, sparse_csr_prod."""

import sys
from pathlib import Path
import torch
import triton.language as tl
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _normalise_dims(dim, ndim=2):
    """Validate ``dim`` against the two dimensions CSR supports."""
    dims = list(dim)
    if not dims:
        return {0, 1}
    normalised = []
    for d in dims:
        d = int(d)
        if d < 0:
            d += ndim
        if not 0 <= d < ndim:
            raise RuntimeError(
                "dimension out of range for a 2-D sparse CSR tensor: " + str(d)
            )
        normalised.append(d)
    if len(set(normalised)) != len(normalised):
        raise RuntimeError("dim lists duplicate entries: " + str(dims))
    if set(normalised) not in ({0}, {1}, {0, 1}):
        raise RuntimeError(
            "sparse CSR prod supports reducing dim [0], [1], [0, 1] or [], "
            "got " + str(dims)
        )
    return set(normalised)


_INT_VAL_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
}


def _prod_acc_dtype(dtype):
    """(torch buffer, Triton constexpr) accumulator pair for ``dtype``."""
    if dtype in _INT_VAL_DTYPES:
        return torch.int64, tl.int64
    return torch.float32, tl.float32


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _total_prod_kernel(val_ptr, out_ptr, N, BLOCK: tl.constexpr, DTYPE: tl.constexpr):
    """Fold the whole payload into one value (single program)."""
    acc = tl.full((), 1, dtype=DTYPE)
    off = 0
    while off < N:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        part = tl.reduce(tl.load(val_ptr + idx, mask=mask, other=1).to(DTYPE), 0, _mul)
        acc *= part
        off += BLOCK
    tl.store(out_ptr, acc)


_BLOCK = 256


@triton.jit
def _row_prod_kernel(
    crow_ptr, val_ptr, out_ptr, cnt_ptr, BLOCK: tl.constexpr, DTYPE: tl.constexpr
):
    """One program per row: multiply the row's contiguous payload segment."""
    r = tl.program_id(0)
    lo = tl.load(crow_ptr + r)
    n = tl.load(crow_ptr + r + 1) - lo

    acc = tl.full((), 1, dtype=DTYPE)
    off = 0
    while off < n:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        part = tl.reduce(
            tl.load(val_ptr + lo + idx, mask=mask, other=1).to(DTYPE),
            0,
            _mul,
        )
        acc *= part
        off += BLOCK

    tl.store(out_ptr + r, acc)
    tl.store(cnt_ptr + r, tl.where(n > 0, 1, 0))


def unwrap_if_constexpr(o):
    return o.value if isinstance(o, tl.constexpr) else o


@tl.constexpr
def get_int_t(num_bits: tl.constexpr, signed: tl.constexpr) -> tl.dtype:
    num_bits = unwrap_if_constexpr(num_bits)
    signed = unwrap_if_constexpr(signed)
    return tl.core.get_int_dtype(num_bits, signed)


@tl.constexpr
def one_zeros(num_bits: tl.constexpr) -> int:
    num_bits = unwrap_if_constexpr(num_bits)
    return 1 << (num_bits - 1)


@triton.jit
def floating_to_uint(x, descending: tl.constexpr = False):
    num_bits: tl.constexpr = x.dtype.primitive_bitwidth
    sdtype = get_int_t(num_bits, True)
    udtype = get_int_t(num_bits, False)
    sx = x.to(sdtype, bitcast=True)
    ux = x.to(udtype, bitcast=True)

    sign_bit_mask_v: tl.constexpr = one_zeros(num_bits)
    sign_bit_mask = tl.full((), value=sign_bit_mask_v, dtype=udtype)
    rshift_bits = tl.full((), value=num_bits - 1, dtype=sdtype)
    mask = sign_bit_mask | (sx >> rshift_bits).to(udtype, bitcast=True)
    tl.static_assert(mask.dtype == udtype, "type mismatch")
    if descending:
        out = ux ^ (~mask)
    else:
        out = ux ^ mask
    return out.to(udtype, bitcast=True)


@tl.constexpr
def zero_ones(num_bits: tl.constexpr) -> int:
    num_bits = unwrap_if_constexpr(num_bits)
    return (1 << (num_bits - 1)) - 1


@triton.jit
def int_to_uint(x, descending: tl.constexpr = False):
    num_bits: tl.constexpr = x.dtype.primitive_bitwidth
    udtype = get_int_t(num_bits, False)
    ux = tl.cast(x, udtype, bitcast=True)
    if descending:
        bit_mask: tl.constexpr = zero_ones(num_bits)
        bit_mask_tensor = tl.full((), value=bit_mask, dtype=udtype)
        out = ux ^ bit_mask_tensor
    else:
        sign_bit_mask: tl.constexpr = one_zeros(num_bits)
        sign_bit_mask_tensor = tl.full((), value=sign_bit_mask, dtype=udtype)
        out = ux ^ sign_bit_mask_tensor
    return out


@triton.jit
def uint_to_uint(x, descending: tl.constexpr = False):
    out = ~x if descending else x
    return out


@triton.jit
def convert_to_uint_preverse_order(x: tl.tensor, descending: tl.constexpr = False):
    if x.dtype.is_floating():
        out = floating_to_uint(x, descending)
    elif x.dtype.is_int_signed():
        out = int_to_uint(x, descending)
    elif x.dtype.is_int_unsigned():
        out = uint_to_uint(x, descending)
    return out


@triton.jit
def compute_global_hist_kernel(
    arr_ptr,
    out_ptr,
    num_passes,
    m,
    n,
    tiles_n_per_cta,
    TILE_N: tl.constexpr,
    TILE_R: tl.constexpr,
    num_bits_per_pass: tl.constexpr,
    descending: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = pid // m
    pid_m = pid % m

    r: tl.constexpr = 2**num_bits_per_pass
    bfe_mask: tl.constexpr = (1 << num_bits_per_pass) - 1
    CTA_TILE_N: tl.constexpr = TILE_N * tiles_n_per_cta
    cta_n_start = CTA_TILE_N * pid_n
    cta_n_end = tl.minimum(cta_n_start + CTA_TILE_N, n)

    for p in range(0, num_passes):
        bit_offset = p * num_bits_per_pass
        for r_start in range(0, r, TILE_R):
            bin_indices = r_start + tl.arange(0, TILE_R)
            acc = tl.zeros((TILE_R, TILE_N), dtype=tl.int64)
            for n_start in range(cta_n_start, cta_n_end, TILE_N):
                n_offsets = n_start + tl.arange(0, TILE_N)
                mask = n_offsets < cta_n_end
                arr = tl.load(arr_ptr + pid_m * n + n_offsets, mask=mask, other=0)
                arr = convert_to_uint_preverse_order(arr, descending)
                key = (arr >> bit_offset) & bfe_mask
                matches = tl.where(mask, (bin_indices[:, None] == key), False)
                acc += matches
            local_sum = tl.sum(acc, axis=1)
            tl.atomic_add(
                out_ptr + pid_m * num_passes * r + p * r + bin_indices,
                local_sum,
                sem="relaxed",
            )


@triton.jit
def sweep(
    arr_ptr,
    associate_arr_ptr,
    out_ptr,
    associate_out_ptr,
    excumsum_bins_ptr,
    status_ptr,
    n_passes,
    pass_id,
    bit_offset,
    m,
    N,
    OUT_N,
    TILE_N: tl.constexpr,
    TILE_R: tl.constexpr,
    k_bits: tl.constexpr,
    descending: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid % m
    pid_n = pid // m
    pid_r = tl.program_id(1)

    aggregate_mask: tl.constexpr = 1 << 30
    inclusive_prefix_mask: tl.constexpr = 1 << 31
    v_mask: tl.constexpr = (1 << 30) - 1
    bfe_mask: tl.constexpr = (1 << k_bits) - 1

    r: tl.constexpr = 2**k_bits
    cta_r_start = pid_r * TILE_R
    cta_r_end = tl.minimum(cta_r_start + TILE_R, r)

    n_offsets = pid_n * TILE_N + tl.arange(0, TILE_N)
    mask = n_offsets < N
    arr = tl.load(arr_ptr + pid_m * N + n_offsets, mask=mask, other=0)
    arr_u = convert_to_uint_preverse_order(arr, descending)
    key = (arr_u >> bit_offset) & bfe_mask
    if associate_arr_ptr is not None:
        associate_arr = tl.load(
            associate_arr_ptr + pid_m * N + n_offsets, mask=mask, other=0
        )

    for bin_index in range(cta_r_start, cta_r_end):
        matches = tl.where(mask, key == bin_index, False)
        local_sum = tl.sum(matches.to(tl.uint32), axis=0)
        pack0 = aggregate_mask | local_sum
        status_offset = pid_m * (r * OUT_N) + bin_index * OUT_N + pid_n
        tl.store(status_ptr + status_offset, pack0, cache_modifier=".cg")

        exclusive_prefix = tl.zeros((), dtype=tl.uint32)
        i_lookback = pid_n - 1
        while i_lookback >= 0:
            flag_offset_i = pid_m * (r * OUT_N) + bin_index * OUT_N + i_lookback
            pack1 = tl.load(status_ptr + flag_offset_i, volatile=True)
            while pack1 == 0:
                pack1 = tl.load(status_ptr + flag_offset_i, volatile=True)
            exclusive_prefix += pack1 & v_mask
            if (pack1 & aggregate_mask) == aggregate_mask:
                i_lookback -= 1
            else:
                i_lookback = -1
        pack2 = inclusive_prefix_mask | (exclusive_prefix + local_sum)
        tl.store(status_ptr + status_offset, pack2, cache_modifier=".cg")

        local_ex_cumsum = tl.cumsum(matches.to(tl.uint32), axis=0) - matches
        ex_cumsum_in_bin = exclusive_prefix + local_ex_cumsum

        ex_cumsum_bins = tl.load(
            excumsum_bins_ptr + pid_m * (n_passes * r) + pass_id * r + bin_index
        )
        pos = ex_cumsum_bins + ex_cumsum_in_bin

        tl.store(out_ptr + pid_m * N + pos, arr, mask=matches)
        if associate_arr_ptr is not None:
            tl.store(
                associate_out_ptr + pid_m * N + pos,
                associate_arr,
                mask=matches,
            )


def radix_sort(arr, k_bits=8, descending=False):
    n = arr.shape[-1]
    m = arr.numel() // n
    assert n < (1 << 30), "we have not implemented 2**30 per launch"
    dtype = arr.dtype
    num_bits = 1 if dtype == torch.bool else (arr.itemsize * 8)

    TILE_N = 1024
    tiles_n_per_cta = 8
    CTA_TILE_N = tiles_n_per_cta * TILE_N

    num_bins = 2**k_bits
    n_passes = triton.cdiv(num_bits, k_bits)
    TILE_R = 16

    grid_n = triton.cdiv(n, CTA_TILE_N)
    grid_for_global_hist = (m * grid_n, 1, 1)

    global_hist = torch.zeros(
        (m, n_passes, num_bins), device=arr.device, dtype=torch.int32
    )
    compute_global_hist_kernel[grid_for_global_hist](
        arr,
        global_hist,
        n_passes,
        m,
        n,
        tiles_n_per_cta,
        TILE_N,
        TILE_R,
        k_bits,
        descending,
    )
    ex_cumsum_bins = torch.cumsum(global_hist, -1) - global_hist
    ex_cumsum_bins = ex_cumsum_bins.to(torch.uint32)

    arr_in = torch.clone(arr)
    indices_in = (
        torch.arange(0, n, dtype=torch.int64, device=arr_in.device)
        .broadcast_to(arr.shape)
        .contiguous()
    )
    arr_out = torch.empty_like(arr)
    indices_out = torch.empty_like(indices_in)

    TILE_R = 8
    grid_r = triton.cdiv(num_bins, TILE_R)
    TILE_N = 2048
    grid_n = triton.cdiv(n, TILE_N)
    grid_for_sweep = (m * grid_n, grid_r)

    status = torch.empty((m, num_bins, grid_n), device=arr.device, dtype=torch.uint32)

    for i in range(0, n_passes):
        bit_offset = i * k_bits
        status.zero_()
        sweep[grid_for_sweep](
            arr_in,
            indices_in,
            arr_out,
            indices_out,
            ex_cumsum_bins,
            status,
            n_passes,
            i,
            bit_offset,
            m,
            n,
            grid_n,
            TILE_N,
            TILE_R,
            k_bits,
            descending,
        )
        arr_in, arr_out = arr_out, arr_in
        indices_in, indices_out = indices_out, indices_in

    return arr_in, indices_in


def sort_stable(inp, *, stable, dim=-1, descending=False):
    _ = stable
    sort_elem_cnt = inp.shape[dim]
    if sort_elem_cnt == 1:
        return inp, torch.zeros_like(inp, dtype=torch.int64)

    if dim < 0:
        dim = dim + inp.ndim
    if dim != inp.ndim - 1:
        inp = torch.movedim(inp, dim, -1).contiguous()
    else:
        inp = inp.contiguous()

    dtype = inp.dtype
    num_bits_per_pass = 1 if dtype == torch.bool else 4
    out, out_index = radix_sort(inp, num_bits_per_pass, descending)

    if dim != inp.ndim - 1:
        out = torch.movedim(out, -1, dim)
        out_index = torch.movedim(out_index, -1, dim)
    return out, out_index


def sort(inp, dim=-1, descending=False):
    return sort_stable(inp, stable=False, dim=dim, descending=descending)


@triton.jit
def _col_count_kernel(col_ptr, cnt_ptr, N, BLOCK: tl.constexpr):
    """Count stored entries per column."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    c = tl.load(col_ptr + idx, mask=mask, other=0).to(tl.int64)
    tl.atomic_add(cnt_ptr + c, 1, mask=mask)


@triton.jit
def _column_segment_prod_kernel(
    prefix_ptr,
    count_ptr,
    col_ptr,
    val_ptr,
    out_ptr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """One program per kept column: multiply its contiguous sorted segment."""
    i = tl.program_id(0)
    column = tl.load(col_ptr + i)
    n = tl.load(count_ptr + column)
    lo = tl.load(prefix_ptr + column) - n

    acc = tl.full((), 1, dtype=DTYPE)
    off = 0
    while off < n:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        part = tl.reduce(
            tl.load(val_ptr + lo + idx, mask=mask, other=1).to(DTYPE),
            0,
            _mul,
        )
        acc *= part
        off += BLOCK

    tl.store(out_ptr + i, acc)


def sparse_csr_prod(self, dim, keepdim=False, *, dtype=None):
    """Multiply a sparse CSR tensor along ``dim``, returning sparse CSR."""
    if self.layout != torch.sparse_csr:
        raise RuntimeError("_sparse_csr_prod expects a sparse CSR input")
    if not keepdim:
        raise RuntimeError(
            "reduction operations on CSR tensors with keepdim=False is unsupported"
        )
    if self.dim() != 2 or self.dense_dim() != 0:
        raise RuntimeError(
            "_sparse_csr_prod supports 2-D CSR tensors with scalar payloads only"
        )

    dims = _normalise_dims(dim)
    crow = self.crow_indices()
    col = self.col_indices()
    values = self.values()
    rows, cols = self.shape[-2], self.shape[-1]
    nnz = values.numel()
    out_dtype = values.dtype if dtype is None else dtype
    device = values.device

    if dtype is not None and out_dtype != values.dtype:
        values = values.to(out_dtype)

    acc_t, acc_const = _prod_acc_dtype(values.dtype)

    if dims == {1}:
        # Integer payloads multiply in their own width; float payloads keep
        # the native kernel's fp32 accumulator width.
        row_prod_acc = torch.empty(rows, dtype=acc_t, device=device)
        touched = torch.empty(rows, dtype=torch.int64, device=device)
        if rows:
            _row_prod_kernel[(rows,)](
                crow, values, row_prod_acc, touched, BLOCK=_BLOCK, DTYPE=acc_const
            )
        row_prod = row_prod_acc.to(out_dtype)
        # Empty rows survive: the output crow mirrors the input layout with
        # one entry per storing row at its original row position.
        keep = touched.bool()
        kept = row_prod[keep]
        new_crow = torch.zeros(rows + 1, dtype=crow.dtype, device=device)
        torch.cumsum(keep.to(crow.dtype), 0, out=new_crow[1:])
        new_col = torch.zeros(int(keep.sum()), dtype=col.dtype, device=device)
        return torch.sparse_csr_tensor(
            new_crow, new_col, kept, (rows, 1), dtype=out_dtype
        )

    if dims == {0}:
        # Stably sort the payload by column so each column owns one
        # contiguous segment -- products have no atomic primitive, so
        # segments are folded sequentially one program at a time.
        order = (
            sort(col)[1] if nnz else torch.empty(0, dtype=torch.int64, device=device)
        )
        sorted_values = values[order] if nnz else values
        counts = torch.zeros(cols, dtype=torch.int64, device=device)
        if nnz:
            grid = (triton.cdiv(nnz, _BLOCK),)
            _col_count_kernel[grid](col, counts, nnz, BLOCK=_BLOCK)
        # Inclusive prefix sum gives each column's segment end; subtract its
        # count inside the reduction kernel to find the segment start.
        prefix = torch.cumsum(counts, 0) if cols else counts
        keep = (
            torch.nonzero(counts).reshape(-1)
            if cols
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        kept = torch.empty(keep.numel(), dtype=out_dtype, device=device)
        if keep.numel():
            _column_segment_prod_kernel[(keep.numel(),)](
                prefix,
                counts,
                keep,
                sorted_values,
                kept,
                BLOCK=_BLOCK,
                DTYPE=acc_const,
            )
        new_col = keep.to(col.dtype)
        new_crow = torch.zeros(2, dtype=crow.dtype, device=device)
        new_crow[1] = keep.numel()
        return torch.sparse_csr_tensor(
            new_crow, new_col, kept, (1, cols), dtype=out_dtype
        )

    # Fully reduced: a single stored value, present only if anything is
    # stored.  With nothing stored the native kernel still allocates a 0-d
    # value buffer (zero-filled) but leaves the descriptor empty
    # (crow = [0, 0]).
    new_crow = torch.zeros(2, dtype=crow.dtype, device=device)
    if nnz:
        kept = torch.empty(1, dtype=out_dtype, device=device)
        _total_prod_kernel[(1,)](values, kept, nnz, BLOCK=_BLOCK, DTYPE=acc_const)
        new_crow[1] = 1
        new_col = torch.zeros(1, dtype=col.dtype, device=device)
    else:
        kept = torch.zeros((), dtype=out_dtype, device=device)
        new_col = torch.empty(0, dtype=col.dtype, device=device)
    return torch.sparse_csr_tensor(new_crow, new_col, kept, (1, 1), dtype=out_dtype)


def _make_csr(rows, cols, degree):
    # Sorted, distinct column indices in every row, with the pattern shifted
    # between rows to spread the reads across the right operand.
    crow = torch.arange(rows + 1, dtype=torch.int64) * degree
    row = torch.arange(rows, dtype=torch.int64)[:, None]
    offsets = torch.arange(degree, dtype=torch.int64) * 17
    indices = ((row * 13 + offsets) % cols).sort(dim=1).values
    values = torch.randint(1, 4, (rows * degree,), dtype=torch.float32)
    return torch.sparse_csr_tensor(crow, indices.reshape(-1), values, size=(rows, cols))


def bench_sparse_csr_prod(rows, cols, degree):
    x = _make_csr(rows, cols, degree)
    # A bounded integer product/sum makes comparison exact even for columns
    # with many entries. Each row still contributes its stored values.
    x.values().remainder_(2).mul_(2).sub_(1)
    benchmark.compare_providers(
        f"sparse_csr_prod(rows={rows}, cols={cols}, degree={degree})",
        {
            "torch": lambda: torch.ops.aten._sparse_csr_prod.dim_dtype(x, [1], True),
            "triton-riscv": lambda: sparse_csr_prod(x, [1], keepdim=True),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (16777216, 1024, 4),
        (16777216, 8192, 8),
        (12582912, 16384, 16),
    ]:
        bench_sparse_csr_prod(*shape)
