from pathlib import Path
import sys
import torch.nn.functional as F
import triton.language as tl
import triton
import logging
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


IS_METAX = "cpu" == "metax"


_COOP_THREADS = 256


def _compute_max_win(in_size: int, out_size: int) -> int:
    return (in_size + out_size - 1) // out_size + 1


@triton.jit
def get_dtype_min(dtype):
    """get a value which is less that all other values of that dtype"""
    dtype_ = dtype.value
    if dtype_.is_floating():
        value: tl.constexpr = float("-inf")
        return value
    if dtype_.is_int_signed():
        width: tl.constexpr = dtype_.int_bitwidth
        value: tl.constexpr = -1 * 2 ** (width - 1)
        return value
    if dtype_.is_int_unsigned():
        value: tl.constexpr = 0
        return value


@triton.jit
def _d_reduce_kernel(
    in_ptr,
    out_val_ptr,
    out_idx_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RETURN_INDICES: tl.constexpr,
):
    """NaN-aware max-reduce over the N dimension of a (M, N, K) tensor.

    Used for the out_d==1 path: reduce the D dimension of (N*C, in_d, H*W).
    Propagates NaN (a NaN in the window wins, matching torch.max) so no
    separate torch ``isnan/where`` re-mask is needed."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_ok = m < M
    k_ok = k < K
    mask = m_ok[:, None] & k_ok[None, :]
    dtype = in_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    acc = tl.full((BLOCK_M, BLOCK_K), min_val, dtype=dtype)
    acc_idx = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.int32)
    base = m[:, None] * (N * K) + k[None, :]
    for d in range(N):
        v = tl.load(in_ptr + base + d * K, mask=mask, other=min_val)
        better = (v > acc) | (v != v)
        acc = tl.where(better, v, acc)
        if RETURN_INDICES:
            acc_idx = tl.where(better, d, acc_idx)
    out_base = m[:, None] * K + k[None, :]
    tl.store(out_val_ptr + out_base, acc.to(dtype), mask=mask)
    if RETURN_INDICES:
        tl.store(out_idx_ptr + out_base, acc_idx.to(tl.int64), mask=mask)


@triton.jit
def _fill_identity_indices_kernel(
    indices_ptr, spatial_total, total_elements: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    tl.store(indices_ptr + offsets, offsets % spatial_total, mask=mask)


@triton.jit
def _kernel_cooperative(
    in_ptr,
    scratch_vals_ptr,
    scratch_idxs_ptr,
    output_ptr,
    indices_ptr,
    in_c,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    FLAT_ELEMS: tl.constexpr,
    COOP_THREADS: tl.constexpr,
    MAX_WIN_D,
    MAX_WIN_H,
    MAX_WIN_W,
    RETURN_INDICES: tl.constexpr,
    REDUCE_IN_F32: tl.constexpr = False,
):
    """Cooperative: one block per output element, T threads scan via chunks."""
    pid = tl.program_id(0)
    valid = pid < FLAT_ELEMS
    out_vol = out_d * out_h * out_w
    hw_out = out_h * out_w
    nc_out = pid // out_vol
    rem = pid % out_vol
    d_out_idx = rem // hw_out
    rem2 = rem % hw_out
    h_out_idx = rem2 // out_w
    w_out_idx = rem2 % out_w
    n_idx = nc_out // in_c
    c_idx = nc_out % in_c
    n_idx = tl.where(valid, n_idx, 0)
    c_idx = tl.where(valid, c_idx, 0)
    d_out_idx = tl.where(valid, d_out_idx, 0)
    h_out_idx = tl.where(valid, h_out_idx, 0)
    w_out_idx = tl.where(valid, w_out_idx, 0)
    d_start = d_out_idx * in_d // out_d
    d_end = ((d_out_idx + 1) * in_d + out_d - 1) // out_d
    d_end = tl.where(d_out_idx == out_d - 1, in_d, d_end)
    win_d = d_end - d_start
    h_start = h_out_idx * in_h // out_h
    h_end = ((h_out_idx + 1) * in_h + out_h - 1) // out_h
    h_end = tl.where(h_out_idx == out_h - 1, in_h, h_end)
    win_h = h_end - h_start
    w_start = w_out_idx * in_w // out_w
    w_end = ((w_out_idx + 1) * in_w + out_w - 1) // out_w
    w_end = tl.where(w_out_idx == out_w - 1, in_w, w_end)
    win_w = w_end - w_start
    win_elems = win_d * win_h * win_w
    hw_win = win_h * win_w
    MAX_WIN_ELEMS = MAX_WIN_D * MAX_WIN_H * MAX_WIN_W
    MAX_CHUNK = tl.cdiv(MAX_WIN_ELEMS, COOP_THREADS)
    dtype = in_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    tid = tl.arange(0, COOP_THREADS)
    in_base = in_ptr + n_idx * in_c * in_d * in_h * in_w + c_idx * in_d * in_h * in_w
    chunk_size = (win_elems + COOP_THREADS - 1) // COOP_THREADS
    maxv = tl.full((COOP_THREADS,), min_val, dtype=dtype)
    maxi = tl.full((COOP_THREADS,), 0, dtype=tl.int64)
    for i in range(MAX_CHUNK):
        flat_pos = tid * chunk_size + i
        in_chunk = i < chunk_size
        kd = flat_pos // hw_win
        rem_k = flat_pos % hw_win
        kh = rem_k // win_w
        kw = rem_k % win_w
        d_in = d_start + kd
        h_in = h_start + kh
        w_in = w_start + kw
        d_ok = (kd < win_d) & (d_in < in_d)
        h_ok = (kh < win_h) & (h_in < in_h)
        w_ok = (kw < win_w) & (w_in < in_w)
        elem_ok = d_ok & h_ok & w_ok
        ptr = in_base + d_in * in_h * in_w + h_in * in_w + w_in
        load_mask = in_chunk & elem_ok
        v = tl.load(ptr, mask=load_mask, other=min_val, cache_modifier=".ca")
        f_idx = d_in * in_h * in_w + h_in * in_w + w_in
        better = (v > maxv) | (v != v)
        maxv = tl.where(
            in_chunk, tl.where(elem_ok, tl.where(better, v, maxv), maxv), maxv
        )
        maxi = tl.where(
            in_chunk, tl.where(elem_ok, tl.where(better, f_idx, maxi), maxi), maxi
        )
    tl.store(scratch_vals_ptr + pid * COOP_THREADS + tid, maxv)
    if RETURN_INDICES:
        tl.store(scratch_idxs_ptr + pid * COOP_THREADS + tid, maxi)
    tl.debug_barrier()
    lane0 = tid == 0
    scr = tl.arange(0, COOP_THREADS)
    v_all = tl.load(scratch_vals_ptr + pid * COOP_THREADS + scr)
    v_eff = tl.where(v_all != v_all, float("inf"), v_all)
    max_v = tl.max(v_eff, axis=0)
    is_max = v_eff == max_v
    first_i = tl.min(tl.where(is_max, scr, COOP_THREADS), axis=0)
    if REDUCE_IN_F32:
        final_v = tl.sum(
            tl.where(
                scr == first_i,
                v_all.to(tl.float32),
                tl.zeros_like(v_all).to(tl.float32),
            ),
            axis=0,
        ).to(v_all.dtype)
    else:
        final_v = tl.sum(tl.where(scr == first_i, v_all, tl.zeros_like(v_all)), axis=0)
    tl.store(output_ptr + pid + 0 * tid, final_v, mask=lane0 & valid)
    if RETURN_INDICES:
        idx_all = tl.load(scratch_idxs_ptr + pid * COOP_THREADS + scr)
        final_i = tl.sum(
            tl.where(scr == first_i, idx_all, tl.zeros_like(idx_all)), axis=0
        )
        tl.store(indices_ptr + pid + 0 * tid, final_i, mask=lane0 & valid)


class _FixedKernel:
    def __init__(self, fn, cfg, reset_to_zero):
        self.fn = fn
        self.arg_names = fn.arg_names
        self.cfg = cfg
        self.reset_to_zero = tuple(reset_to_zero)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, grid=grid, **kwargs)

    def run(self, *args, **kwargs):
        kwargs.setdefault("warmup", False)
        for name, value in self.cfg.kwargs.items():
            kwargs.setdefault(name, value)
        arguments = dict(zip(self.arg_names, args)) | kwargs
        if not kwargs.get("warmup", False):
            for name in self.reset_to_zero:
                arguments[name].zero_()
            if self.cfg.pre_hook is not None:
                self.cfg.pre_hook(arguments)
        return self.fn.run(*args, **kwargs)


def fixed_config(configs, key=(), reset_to_zero=None, **options):
    if not configs:
        raise ValueError("A concrete CPU launch configuration is required")
    # restore_value only protects inputs during repeated autotuning trials.
    # There are no trials here: the selected kernel executes once.
    if options.get("pre_hook") or options.get("post_hook"):
        raise ValueError(
            "This operator needs an explicit CPU adaptation of its tuning hooks"
        )
    cfg = configs[0]
    return lambda fn: _FixedKernel(fn, cfg, reset_to_zero or ())


@fixed_config(
    configs=[triton.Config({"OUT_PER_BLOCK": 256, "CHAN_PER_BLOCK": 1}, num_warps=1)],
    key=[
        "MAX_WIN_D",
        "MAX_WIN_H",
        "MAX_WIN_W",
        "in_c",
        "in_n",
        "out_d",
        "out_h",
        "out_w",
    ],
)
@triton.jit
def _kernel_direct(
    in_ptr,
    out_ptr,
    idx_ptr,
    in_n,
    in_c,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    MAX_WIN_D,
    MAX_WIN_H,
    MAX_WIN_W,
    OUT_PER_BLOCK: tl.constexpr,
    CHAN_PER_BLOCK: tl.constexpr,
    RETURN_INDICES: tl.constexpr,
):
    """Direct-scan: each thread independently scans one output element."""
    pid = tl.program_id(0)
    block_start = pid * OUT_PER_BLOCK
    c_groups = (in_c + CHAN_PER_BLOCK - 1) // CHAN_PER_BLOCK
    flat_elems = in_n * c_groups * out_d * out_h * out_w
    tid = tl.arange(0, OUT_PER_BLOCK)
    flat_idx = block_start + tid
    valid = flat_idx < flat_elems
    tmp = flat_idx
    w_out_pos = tmp % out_w
    tmp //= out_w
    h_out_pos = tmp % out_h
    tmp //= out_h
    d_out_pos = tmp % out_d
    tmp //= out_d
    c_group = tmp % c_groups
    tmp //= c_groups
    n_idx = tmp
    n_idx = tl.where(valid, n_idx, 0)
    c_group = tl.where(valid, c_group, 0)
    d_out_pos = tl.where(valid, d_out_pos, 0)
    h_out_pos = tl.where(valid, h_out_pos, 0)
    w_out_pos = tl.where(valid, w_out_pos, 0)
    c_base = c_group * CHAN_PER_BLOCK
    d_start = d_out_pos * in_d // out_d
    win_d = ((d_out_pos + 1) * in_d + out_d - 1) // out_d - d_start
    h_start = h_out_pos * in_h // out_h
    win_h = ((h_out_pos + 1) * in_h + out_h - 1) // out_h - h_start
    w_start = w_out_pos * in_w // out_w
    win_w = ((w_out_pos + 1) * in_w + out_w - 1) // out_w - w_start
    dtype = in_ptr.type.element_ty
    min_val = get_dtype_min(dtype)
    out_dhw = out_d * out_h * out_w
    for c_off in range(CHAN_PER_BLOCK):
        c_idx = c_base + c_off
        chan_valid = (c_idx < in_c) & valid
        in_base = (
            in_ptr + n_idx * in_c * in_d * in_h * in_w + c_idx * in_d * in_h * in_w
        )
        acc_val = tl.full((OUT_PER_BLOCK,), min_val, dtype=dtype)
        acc_idx = (
            tl.full((OUT_PER_BLOCK,), -1, dtype=tl.int64) if RETURN_INDICES else acc_val
        )
        for kd in range(MAX_WIN_D):
            d_in_raw = d_start + kd
            d_valid = (kd < win_d) & (d_in_raw < in_d) & chan_valid
            d_s = tl.where(d_valid, d_in_raw, 0)
            d_off = d_s * in_h * in_w
            for kh in range(MAX_WIN_H):
                h_in_raw = h_start + kh
                h_valid = (kh < win_h) & (h_in_raw < in_h) & chan_valid
                h_s = tl.where(h_valid, h_in_raw, 0)
                dh_off = d_off + h_s * in_w
                for kw in range(MAX_WIN_W):
                    w_in_raw = w_start + kw
                    w_valid = (kw < win_w) & (w_in_raw < in_w) & chan_valid
                    in_mask = d_valid & h_valid & w_valid
                    w_s = tl.where(w_valid, w_in_raw, 0)
                    off = dh_off + w_s
                    cv = tl.load(
                        in_base + off, mask=in_mask, other=min_val, cache_modifier=".ca"
                    )
                    is_new = (cv > acc_val) | (cv != cv)
                    acc_val = tl.where(is_new, cv, acc_val)
                    if RETURN_INDICES:
                        ci = d_s * in_h * in_w + h_s * in_w + w_s
                        acc_idx = tl.where(is_new & in_mask, ci, acc_idx)
        out_off = (
            n_idx * in_c * out_dhw
            + c_idx * out_dhw
            + d_out_pos * out_h * out_w
            + h_out_pos * out_w
            + w_out_pos
        )
        tl.store(out_ptr + out_off, acc_val, mask=valid & chan_valid)
        if RETURN_INDICES:
            tl.store(idx_ptr + out_off, acc_idx, mask=valid & chan_valid)


@triton.jit
def _merge_outd1_indices_kernel(
    spatial_indices_ptr,
    d_argmax_ptr,
    output_indices_ptr,
    n_elements,
    in_c,
    in_h,
    in_w,
    out_h,
    out_w,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    out_spatial = out_h * out_w
    nc_idx = offsets // out_spatial
    rem = offsets % out_spatial
    h_out_pos = rem // out_w
    w_out_pos = rem % out_w
    n_idx = nc_idx // in_c
    c_idx = nc_idx % in_c
    n_idx = tl.where(mask, n_idx, 0)
    c_idx = tl.where(mask, c_idx, 0)
    h_out_pos = tl.where(mask, h_out_pos, 0)
    w_out_pos = tl.where(mask, w_out_pos, 0)
    spatial_idx = tl.load(spatial_indices_ptr + offsets, mask=mask, other=0)
    h_best = spatial_idx // in_w
    w_best = spatial_idx % in_w
    d_off = n_idx * in_c * in_h * in_w + c_idx * in_h * in_w + h_best * in_w + w_best
    d_best = tl.load(d_argmax_ptr + d_off, mask=mask, other=0)
    tl.store(
        output_indices_ptr + offsets, d_best * in_h * in_w + spatial_idx, mask=mask
    )


logger = logging.getLogger(__name__)


def adaptive_max_pool3d(input: torch.Tensor, output_size, return_indices=None):
    """3D adaptive max pooling.

    Mirrors ``torch.nn.functional.adaptive_max_pool3d``:
      ``return_indices=True``  → ``(output, indices)``
      ``return_indices=False`` → pooled output tensor only (kernels skip ALL
          argmax/index computation)
      ``return_indices=None``  (default; also what the aten dispatcher passes,
      whose schema is ``(Tensor, int[3]) -> (Tensor, Tensor)``) → the 2-tuple
      with real indices, since ``torch.adaptive_max_pool3d_with_indices``
      consumes them.
    """
    if return_indices is None:
        return_indices = True
    want_indices = bool(return_indices)
    logger.debug("GEMS ADAPTIVE_MAX_POOL3D")
    input = input.contiguous()
    if isinstance(output_size, int):
        output_size = [output_size, output_size, output_size]
    out_d, out_h, out_w = output_size
    in_n, in_c, in_d, in_h, in_w = input.shape
    if (
        out_d == 0
        or out_h == 0
        or out_w == 0
        or (in_d == 0)
        or (in_h == 0)
        or (in_w == 0)
    ):
        output = torch.empty(
            (in_n, in_c, out_d, out_h, out_w), device=input.device, dtype=input.dtype
        )
        if want_indices:
            indices = torch.empty_like(output, dtype=torch.int64)
            return (output, indices)
        return output
    if in_d == out_d and in_h == out_h and (in_w == out_w):
        if want_indices:
            spatial_total = in_d * in_h * in_w
            indices = torch.empty(
                (in_n, in_c, out_d, out_h, out_w),
                device=input.device,
                dtype=torch.int64,
            )
            _fill_identity_indices_kernel[triton.cdiv(indices.numel(), 1024),](
                indices, spatial_total, indices.numel(), BLOCK_SIZE=1024
            )
            return (input, indices)
        return input
    if out_d == 1 and out_h == 1 and (out_w == 1):
        spatial_volume = in_d * in_h * in_w
        if spatial_volume >= 4:
            nc = in_n * in_c
            output = torch.empty(
                (in_n, in_c, 1, 1, 1), device=input.device, dtype=input.dtype
            )
            T = _COOP_THREADS
            sv = torch.empty(nc * T, device=input.device, dtype=input.dtype)
            if want_indices:
                si = torch.empty(nc * T, device=input.device, dtype=torch.int64)
                indices = torch.empty(
                    (in_n, in_c, 1, 1, 1), device=input.device, dtype=torch.int64
                )
            else:
                si = sv
                indices = sv
            flat_in = input.reshape(-1, spatial_volume)
            _kernel_cooperative[nc,](
                flat_in,
                sv,
                si,
                output.view(-1),
                indices.view(-1),
                in_c=1,
                in_d=spatial_volume,
                in_h=1,
                in_w=1,
                out_d=1,
                out_h=1,
                out_w=1,
                FLAT_ELEMS=nc,
                COOP_THREADS=_COOP_THREADS,
                MAX_WIN_D=spatial_volume + 1,
                MAX_WIN_H=1,
                MAX_WIN_W=1,
                RETURN_INDICES=want_indices,
                REDUCE_IN_F32=IS_METAX,
            )
            if want_indices:
                return (output, indices)
            return output
    d_argmax_saved = None
    if out_d == 1 and in_d > 1:
        if in_d <= 16:
            total = in_n * in_c * 1 * out_h * out_w
            output = torch.empty(
                (in_n, in_c, 1, out_h, out_w), device=input.device, dtype=input.dtype
            )
            indices = (
                torch.empty_like(output, dtype=torch.int64) if want_indices else output
            )

            def grid(meta):
                return (triton.cdiv(total, meta["OUT_PER_BLOCK"]),)

            _kernel_direct[grid](
                input,
                output,
                indices,
                in_n,
                in_c,
                in_d,
                in_h,
                in_w,
                1,
                out_h,
                out_w,
                MAX_WIN_D=_compute_max_win(in_d, 1),
                MAX_WIN_H=_compute_max_win(in_h, out_h),
                MAX_WIN_W=_compute_max_win(in_w, out_w),
                RETURN_INDICES=want_indices,
            )
            if want_indices:
                return (output, indices)
            return output
        else:
            m = in_n * in_c
            n = in_d
            k = in_h * in_w
            d_reduced = torch.empty(
                (in_n, in_c, in_h, in_w), device=input.device, dtype=input.dtype
            )
            if want_indices:
                d_argmax_saved = torch.empty(
                    (in_n, in_c, in_h, in_w), device=input.device, dtype=torch.int64
                )
            else:
                d_argmax_saved = d_reduced
            block_m = 64
            block_k = min(64, triton.next_power_of_2(k))
            grid = (triton.cdiv(m, block_m), triton.cdiv(k, block_k))
            _d_reduce_kernel[grid](
                input,
                d_reduced,
                d_argmax_saved,
                m,
                n,
                k,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                RETURN_INDICES=want_indices,
            )
            input = d_reduced.unsqueeze(2)
            in_d = 1
            if in_h == out_h and in_w == out_w:
                output = input
                if want_indices:
                    hw = in_h * in_w
                    base_spatial = torch.arange(
                        hw, device=input.device, dtype=torch.int64
                    ).view(1, 1, 1, out_h, out_w)
                    indices = d_argmax_saved.unsqueeze(2) * hw + base_spatial
                    return (output, indices)
                return output
    max_win_d = _compute_max_win(in_d, out_d)
    max_win_h = _compute_max_win(in_h, out_h)
    max_win_w = _compute_max_win(in_w, out_w)
    total_output = in_n * in_c * out_d * out_h * out_w
    win_size = max_win_d * max_win_h * max_win_w
    output = torch.empty(
        (in_n, in_c, out_d, out_h, out_w), device=input.device, dtype=input.dtype
    )
    indices = torch.empty_like(output, dtype=torch.int64) if want_indices else output
    flat_k1 = total_output
    if total_output <= 64 and win_size >= 1024:
        T = _COOP_THREADS
        sv = torch.empty(total_output * T, device=input.device, dtype=input.dtype)
        if want_indices:
            si = torch.empty(total_output * T, device=input.device, dtype=torch.int64)
        else:
            si = sv
        _kernel_cooperative[total_output,](
            input,
            sv,
            si,
            output.view(-1),
            indices.view(-1),
            in_c,
            in_d,
            in_h,
            in_w,
            out_d,
            out_h,
            out_w,
            FLAT_ELEMS=total_output,
            COOP_THREADS=_COOP_THREADS,
            MAX_WIN_D=max_win_d,
            MAX_WIN_H=max_win_h,
            MAX_WIN_W=max_win_w,
            RETURN_INDICES=want_indices,
            REDUCE_IN_F32=IS_METAX,
        )
    else:

        def grid(meta):
            return (triton.cdiv(flat_k1, meta["OUT_PER_BLOCK"]),)

        _kernel_direct[grid](
            input,
            output,
            indices,
            in_n,
            in_c,
            in_d,
            in_h,
            in_w,
            out_d,
            out_h,
            out_w,
            MAX_WIN_D=max_win_d,
            MAX_WIN_H=max_win_h,
            MAX_WIN_W=max_win_w,
            RETURN_INDICES=want_indices,
        )
    if d_argmax_saved is not None and want_indices:
        _merge_outd1_indices_kernel[triton.cdiv(indices.numel(), 256),](
            indices.view(-1),
            d_argmax_saved,
            indices.view(-1),
            indices.numel(),
            in_c,
            in_h,
            in_w,
            out_h,
            out_w,
            BLOCK_SIZE=256,
        )
    if want_indices:
        return (output, indices)
    return output


def bench_adaptive_max_pool3d(batch):
    torch.manual_seed(99)
    x = torch.randn((batch, 4) + (12, 16, 20), dtype=torch.float32)
    return benchmark.compare_providers(
        f"adaptive_max_pool3d(batch={batch})",
        {
            "torch": lambda: F.adaptive_max_pool3d(x, (7, 7, 7), return_indices=True),
            "triton-riscv": lambda: adaptive_max_pool3d(x, (7, 7, 7)),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for batch in [
        8120,
        6456,
        9866,
    ]:
        bench_adaptive_max_pool3d(batch)
