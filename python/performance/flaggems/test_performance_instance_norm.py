"""Triton implementation of the FlagGems fused instance normalization.

Ported from upstream FlagGems fused/instance_norm.py.

InstanceNorm over a (B, C, *) input: each (b, c) channel slice of
N = prod(shape[2:]) elements is normalized with its own statistics.

    y = (x - mean) / sqrt(var + eps) * weight[c] + bias[c]

Training (use_input_stats=True) computes the stats from the input and,
when running_mean/running_var are provided, refreshes them in place with
the batch statistics: biased variance drives the normalization, while the
running_var update uses the unbiased (Bessel, N/(N-1)) variance as in
aten, recovered from the saved rstd as

    var = max(1 / rstd**2 - eps, 0)

The clamp matters: on an exactly-constant channel the recovered biased
variance is a tiny negative number (subtractive cancellation), which
would propagate into a negative running_var at momentum=1.0.
Eval (use_input_stats=False) normalizes with the running statistics.

The autograd backward matches the aten formula:

    dL/dx = rstd * (dy*w - mean(dy*w) - x_hat * mean(dy*w * x_hat))
    dL/dw = sum(dy * x_hat)    dL/db = sum(dy)

Stat-kernel dispatch mirrors the upstream/house layernorm split by row
length N: N <= 128 multiline tiles, N <= 4096 one-row persistent tiles,
otherwise a strided parallel-Welford loop kernel (so N > 4096 never
materializes a next_power_of_2(N) tile).  The eval kernel loops over N in
chunks for the same reason.

Porting notes (repo conventions):
  - @libentry / @triton.autotune stripped: fixed tile sizes as in
    layernorm.py.
  - the persistent stat kernels re-center (m0 + sum(x - m0)/N) before the
    variance pass so the fp32 mean is correctly rounded; this is what
    keeps near-constant channels (x = 1 + 1e-6 noise) inside the pinned
    tolerance against a float64 reference.
  - the reversed second sweep with eviction_policy in the loop kernel was
    flattened to a plain forward sweep (a cache hint, not semantics).
  - mean/rstd saved for backward are always float32 (upstream
    get_accumulator_dtype behavior), including for float16 input.
  - in the dx backward kernel the per-channel weight is loaded as a 1-D
    row block and expanded with [:, None]; a masked load on a 2-D
    (BLOCK_ROW, 1) pointer block built from ``rows % C`` miscompiles
    (segfault at launch) on this backend, so keep the 1-D form.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import torch.nn.functional as F

import math
from typing import Optional

import torch
import triton
import triton.language as tl

Tensor = torch.Tensor


@triton.jit(do_not_specialize=["eps"])
def instance_norm_persistent_kernel_multiline(
    in_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    out_mean_ptr,  # pointer to the mean
    out_rstd_ptr,  # pointer to the 1/std
    M,  # M = B * C
    N,
    C,
    eps,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    HAS_WEIGHT_BIAS: tl.constexpr,
):
    # Map the program id to the rows of X and Y it should compute.
    pid = tl.program_id(0)
    m_offsets = pid * TILE_M + tl.arange(0, TILE_M)
    m_mask = m_offsets < M

    n_offsets = tl.arange(0, TILE_N)[None, :]
    n_mask = n_offsets < N
    mask = m_mask[:, None] & n_mask

    x = tl.load(in_ptr + m_offsets[:, None] * N + n_offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    # two-pass stats, re-centered so the mean is correctly rounded in fp32
    m0 = tl.sum(x, axis=1) / N
    d0 = tl.where(mask, x - m0[:, None], 0.0)
    c = tl.sum(d0, axis=1) / N
    d = tl.where(mask, d0 - c[:, None], 0.0)
    m = m0 + c
    sum_square = tl.sum(d * d, axis=1)  # sum of square of deviation
    var = sum_square / N
    rstd = tl.math.rsqrt(var + eps)

    tl.store(out_mean_ptr + m_offsets, m, mask=m_mask)
    tl.store(out_rstd_ptr + m_offsets, rstd, mask=m_mask)

    if HAS_WEIGHT_BIAS:
        w = tl.load(weight_ptr + m_offsets % C, mask=m_mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + m_offsets % C, mask=m_mask, other=0.0).to(tl.float32)
        out = d * rstd[:, None] * w[:, None] + b[:, None]
    else:
        out = d * rstd[:, None]

    tl.store(out_ptr + m_offsets[:, None] * N + n_offsets, out, mask=mask)


@triton.jit(do_not_specialize=["eps"])
def instance_norm_persistent_kernel(
    in_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    out_mean_ptr,  # pointer to the mean
    out_rstd_ptr,  # pointer to the 1/std
    M,  # M = B * C
    N,
    C,
    eps,
    TILE_N: tl.constexpr,
    HAS_WEIGHT_BIAS: tl.constexpr,
):
    # using 1d tile makes code clean
    # Map the program id to the row of X and Y it should compute.
    pid = tl.program_id(0)
    m_mask = pid < M
    c_offsets = pid % C

    n_offsets = tl.arange(0, TILE_N)
    mask = n_offsets < N

    x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
    # two-pass stats, re-centered so the mean is correctly rounded in fp32
    m0 = tl.sum(x) / N
    d0 = tl.where(mask, x - m0, 0.0)
    c = tl.sum(d0) / N
    d = tl.where(mask, d0 - c, 0.0)
    m = m0 + c
    sum_square = tl.sum(d * d)  # sum of square of deviation
    var = sum_square / N
    rstd = tl.math.rsqrt(var + eps)

    tl.store(out_mean_ptr + pid, m)
    tl.store(out_rstd_ptr + pid, rstd)

    if HAS_WEIGHT_BIAS:
        w = tl.load(weight_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
        out = d * rstd * w + b
    else:
        out = d * rstd

    tl.store(out_ptr + pid * N + n_offsets, out, mask=mask)


@triton.jit(do_not_specialize=["eps"])
def instance_norm_loop_kernel(
    in_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    out_mean_ptr,  # pointer to the mean
    out_rstd_ptr,  # pointer to the 1/std
    M,  # M = B * C
    N,
    C,
    eps,
    TILE_N: tl.constexpr,
    HAS_WEIGHT_BIAS: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    pid = tl.program_id(0)
    m_mask = pid < M
    c_offsets = pid % C

    # parallel Welford: each lane of the (TILE_N,) accumulator owns the
    # strided subsequence {step * TILE_N + lane}
    m = tl.zeros((TILE_N,), dtype=tl.float32)  # mean
    s = tl.zeros((TILE_N,), dtype=tl.float32)  # sum((x - m)^2)
    cnt = tl.zeros((TILE_N,), dtype=tl.int32)
    num_steps = tl.cdiv(N, TILE_N)
    for step in range(0, num_steps - 1, 1):
        start_n = step * TILE_N
        n_offsets = start_n + tl.arange(0, TILE_N)
        x = tl.load(in_ptr + pid * N + n_offsets).to(tl.float32)
        new_m = m + (x - m) / (step + 1)
        new_s = s + (x - new_m) * (x - m)
        cnt += 1
        m = new_m
        s = new_s

    # the last step needs masking
    for step in range(num_steps - 1, num_steps, 1):
        start_n = step * TILE_N
        n_offsets = start_n + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
        new_m = tl.where(mask, m + (x - m) / (step + 1), m)
        new_s = tl.where(mask, s + (x - new_m) * (x - m), s)
        cnt += mask.to(tl.int32)
        m = new_m
        s = new_s

    final_m = tl.sum(m * cnt) / N
    var = tl.sum(s + cnt * (m - final_m) * (m - final_m)) / N
    rstd = tl.math.rsqrt(var + eps)
    m = final_m
    # Write mean / rstd
    tl.store(out_mean_ptr + pid, m)
    tl.store(out_rstd_ptr + pid, rstd)

    if HAS_WEIGHT_BIAS:
        w = tl.load(weight_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
    else:
        w = 1
        b = 0

    # Normalize and apply linear transformation
    for start_n in range(0, N, TILE_N):
        n_offsets = start_n + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
        out = w * (x - m) * rstd + b
        tl.store(out_ptr + pid * N + n_offsets, out, mask=mask)


@triton.jit(do_not_specialize=["eps"])
def instance_norm_use_running_stats_kernel(
    in_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    running_mean_ptr,  # pointer to the mean
    running_var_ptr,  # pointer to the var
    out_mean_ptr,  # pointer to the mean
    out_rstd_ptr,  # pointer to the 1/std
    M,  # M = B * C
    N,
    C,
    eps,
    TILE_N: tl.constexpr,
    HAS_WEIGHT_BIAS: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    pid = tl.program_id(0)
    m_mask = pid < M
    c_offsets = pid % C

    m = tl.load(running_mean_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
    var = tl.load(running_var_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(var + eps)

    tl.store(out_mean_ptr + pid, m)
    tl.store(out_rstd_ptr + pid, rstd)

    if HAS_WEIGHT_BIAS:
        w = tl.load(weight_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + c_offsets, mask=m_mask, other=0.0).to(tl.float32)
    else:
        w = 1
        b = 0

    for start_n in range(0, N, TILE_N):
        n_offsets = start_n + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(in_ptr + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
        out = w * (x - m) * rstd + b
        tl.store(out_ptr + pid * N + n_offsets, out, mask=mask)


@triton.jit
def update_running_stats_kernel(
    mean_ptr,  # pointer to the mean
    rstd_ptr,  # pointer to the 1/std
    running_mean_ptr,
    running_var_ptr,
    momentum,
    B,
    C,
    N,
    eps,
    BLOCK_BATCH_SIZE: tl.constexpr = 1,
    BLOCK_CHANNEL_SIZE: tl.constexpr = 2048,
):
    cid = tl.program_id(0) * BLOCK_CHANNEL_SIZE + tl.arange(0, BLOCK_CHANNEL_SIZE)
    col_mask = cid < C
    running_mean = tl.load(running_mean_ptr + cid, mask=col_mask, other=0.0).to(
        tl.float32
    )
    running_var = tl.load(running_var_ptr + cid, mask=col_mask, other=0.0).to(
        tl.float32
    )

    new_mean = tl.zeros((BLOCK_CHANNEL_SIZE,), dtype=tl.float32)
    new_var = tl.zeros((BLOCK_CHANNEL_SIZE,), dtype=tl.float32)
    for b in range(0, B, BLOCK_BATCH_SIZE):
        bid = b * BLOCK_BATCH_SIZE + tl.arange(0, BLOCK_BATCH_SIZE)[:, None]
        row_mask = bid < B
        mask = row_mask & col_mask[None, :]
        mean = tl.load(mean_ptr + bid * C + cid[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        rstd = tl.load(rstd_ptr + bid * C + cid[None, :], mask=mask, other=1.0).to(
            tl.float32
        )
        # rstd = rsqrt(var_biased + eps), so 1 / rstd**2 - eps == var_biased.
        # Subtract eps (not add) and clamp at 0 so subtractive cancellation
        # on a near-constant channel can never produce a negative
        # running_var.
        var = tl.maximum(1 / (rstd * rstd) - eps, 0.0) * N / (N - 1)
        # NOTE: use unbiased var to update running_var

        new_mean += tl.sum(mean, axis=0)
        new_var += tl.sum(var, axis=0)

    new_running_mean = (1 - momentum) * running_mean + momentum * new_mean / B
    new_running_var = (1 - momentum) * running_var + momentum * new_var / B

    tl.store(running_mean_ptr + cid, new_running_mean, mask=col_mask)
    tl.store(running_var_ptr + cid, new_running_var, mask=col_mask)


@triton.jit
def instance_norm_backward_kernel(
    dY,
    X,
    W,
    Mean,  # [B, C]
    Rstd,  # [B, C]
    dX,
    M,  # M = B * C
    N,
    C,
    BLOCK_ROW_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
    HAS_WEIGHT_BIAS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROW_SIZE + tl.arange(0, BLOCK_ROW_SIZE)
    row_mask = rows < M
    pid = rows[:, None]
    dY += pid * N
    X += pid * N
    dX += pid * N
    Mean += pid
    Rstd += pid

    mean = tl.load(Mean, mask=row_mask[:, None], other=0.0).to(tl.float32)
    rstd = tl.load(Rstd, mask=row_mask[:, None], other=1.0).to(tl.float32)
    if HAS_WEIGHT_BIAS:
        w = tl.load(W + rows % C, mask=row_mask, other=0.0).to(tl.float32)[:, None]
    else:
        w = 1

    dx_part2 = tl.zeros([BLOCK_ROW_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)
    dx_part3 = tl.zeros([BLOCK_ROW_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)

    for off in range(0, N, BLOCK_COL_SIZE):
        cols = off + tl.arange(0, BLOCK_COL_SIZE)
        col_mask = cols[None, :] < N
        mask = row_mask[:, None] & col_mask
        dy = tl.load(dY + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x - mean, 0.0)
        x_hat = x * rstd
        dx_hat = dy * w
        dx_part2 += dx_hat
        dx_part3 += dx_hat * x_hat

    dx_2 = tl.sum(dx_part2, axis=1)[:, None]
    dx_3 = tl.sum(dx_part3, axis=1)[:, None]

    for off in range(0, N, BLOCK_COL_SIZE):
        cols = off + tl.arange(0, BLOCK_COL_SIZE)
        col_mask = cols[None, :] < N
        mask = row_mask[:, None] & col_mask
        dy = tl.load(dY + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x - mean, 0.0)
        x_hat = x * rstd
        dx_hat = dy * w
        dx = rstd * (dx_hat - (dx_2 + x_hat * dx_3) / N)
        tl.store(dX + cols, dx, mask=mask)


@triton.jit
def weight_bias_backward_kernel(
    dY,
    X,
    Mean,  # [B, C]
    Rstd,  # [B, C]
    dW,
    dB,
    M,
    N,
    B,
    C,
    BLOCK_BATCH_SIZE: tl.constexpr,
    BLOCK_COL_SIZE: tl.constexpr,
):
    # One program per channel: the (batch, spatial) tile is the only block
    # axis; mean/rstd are loaded per (batch, channel) row.
    cid = tl.program_id(0)

    accW = tl.zeros([BLOCK_BATCH_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)
    accB = tl.zeros([BLOCK_BATCH_SIZE, BLOCK_COL_SIZE], dtype=tl.float32)

    for b_off in range(0, B, BLOCK_BATCH_SIZE):
        bid = b_off + tl.arange(0, BLOCK_BATCH_SIZE)[:, None]
        row_mask = bid < B
        mid = bid * C + cid
        mean = tl.load(Mean + mid, mask=row_mask, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd + mid, mask=row_mask, other=1.0).to(tl.float32)
        for off in range(0, N, BLOCK_COL_SIZE):
            cols = off + tl.arange(0, BLOCK_COL_SIZE)
            mask = row_mask & (cols < N)[None, :]
            dy = tl.load(dY + mid * N + cols[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            x = tl.load(X + mid * N + cols[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            x = tl.where(mask, x - mean, 0.0)
            accW += dy * x * rstd
            accB += dy
    dw = tl.sum(accW)
    db = tl.sum(accB)
    tl.store(dW + cid, dw)
    tl.store(dB + cid, db)


class InstanceNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight=None,
        bias=None,
        running_mean=None,
        running_var=None,
        use_input_stats=True,
        momentum=0.1,
        eps=1e-5,
    ):
        assert len(x.shape) in [
            3,
            4,
            5,
        ], (
            "x.shape should be [B, C, N] or [B, C, H, W] or [B, C, H, W, L], "
            f"but got {x.shape}"
        )
        B, C = x.shape[:2]
        N = math.prod(x.shape[2:])
        M = x.numel() // N

        x = x.contiguous()
        weight = None if weight is None else weight.contiguous()
        bias = None if bias is None else bias.contiguous()
        y = torch.empty_like(x)

        has_weight_bias = weight is not None
        if has_weight_bias:
            assert bias is not None

        has_running_stats = running_mean is not None
        if use_input_stats and N <= 1:
            raise ValueError(
                f"Expected more than 1 spatial element when training, got input size {x.shape}"
            )
        if has_running_stats:
            assert running_var is not None, (
                "running_mean and running_var should not both be None"
            )
            assert (
                running_mean.shape == running_var.shape and running_mean.shape[0] == C
            ), f"running_mean and running_var should have shape as {[C]}"
            assert running_mean.dtype == running_var.dtype, (
                "running_mean and running_var should have the same dtype"
            )
        if not use_input_stats:
            assert has_running_stats, (
                "Expected running_mean and running_var to be defined when use_input_stats is False"
            )

        mean = torch.empty(size=(B, C), dtype=torch.float32, device=x.device)
        rstd = torch.empty(size=(B, C), dtype=torch.float32, device=x.device)

        if use_input_stats:
            if N <= 128:
                TILE_N = triton.next_power_of_2(N)
                TILE_M = triton.cdiv(1024, TILE_N)
                grid = (triton.cdiv(M, TILE_M), 1, 1)
                instance_norm_persistent_kernel_multiline[grid](
                    x,
                    y,
                    weight,
                    bias,
                    mean,
                    rstd,
                    M,
                    N,
                    C,
                    eps,
                    TILE_M=TILE_M,
                    TILE_N=TILE_N,
                    HAS_WEIGHT_BIAS=has_weight_bias,
                )
            elif N <= 4096:
                TILE_N = triton.next_power_of_2(N)
                grid = (M, 1, 1)
                instance_norm_persistent_kernel[grid](
                    x,
                    y,
                    weight,
                    bias,
                    mean,
                    rstd,
                    M,
                    N,
                    C,
                    eps,
                    TILE_N=TILE_N,
                    HAS_WEIGHT_BIAS=has_weight_bias,
                )
            else:
                grid = (M, 1, 1)
                instance_norm_loop_kernel[grid](
                    x,
                    y,
                    weight,
                    bias,
                    mean,
                    rstd,
                    M,
                    N,
                    C,
                    eps,
                    TILE_N=1024,
                    HAS_WEIGHT_BIAS=has_weight_bias,
                )
            if has_running_stats:
                # update running stats with the unbiased batch variance
                grid = (triton.cdiv(C, 2048), 1, 1)
                update_running_stats_kernel[grid](
                    mean,
                    rstd,
                    running_mean,
                    running_var,
                    momentum,
                    B,
                    C,
                    N,
                    eps,
                )
        else:
            grid = (M, 1, 1)
            instance_norm_use_running_stats_kernel[grid](
                x,
                y,
                weight,
                bias,
                running_mean,
                running_var,
                mean,
                rstd,
                M,
                N,
                C,
                eps,
                TILE_N=1024,
                HAS_WEIGHT_BIAS=has_weight_bias,
            )

        ctx.save_for_backward(x, weight, mean, rstd)
        ctx.M = M
        ctx.N = N
        ctx.C = C
        ctx.has_weight_bias = has_weight_bias
        return y

    @staticmethod
    def backward(ctx, out_grad):
        out_grad = out_grad.contiguous()
        x, weight, mean, rstd = ctx.saved_tensors
        M = ctx.M
        N = ctx.N
        C = ctx.C
        B = M // C

        in_grad = torch.empty_like(x)
        BLOCK_ROW_SIZE = 16
        BLOCK_COL_SIZE = 64
        grid = (triton.cdiv(M, BLOCK_ROW_SIZE), 1, 1)
        instance_norm_backward_kernel[grid](
            out_grad,
            x,
            weight,
            mean,
            rstd,
            in_grad,
            M,
            N,
            C,
            BLOCK_ROW_SIZE=BLOCK_ROW_SIZE,
            BLOCK_COL_SIZE=BLOCK_COL_SIZE,
            HAS_WEIGHT_BIAS=ctx.has_weight_bias,
        )

        if ctx.has_weight_bias:
            grid = (C, 1, 1)
            weight_grad = torch.empty_like(weight)
            bias_grad = torch.empty_like(weight)
            weight_bias_backward_kernel[grid](
                out_grad,
                x,
                mean,
                rstd,
                weight_grad,
                bias_grad,
                M,
                N,
                B,
                C,
                BLOCK_BATCH_SIZE=4,
                BLOCK_COL_SIZE=BLOCK_COL_SIZE,
            )
        else:
            weight_grad = None
            bias_grad = None
        return in_grad, weight_grad, bias_grad, None, None, None, None, None


def instance_norm(
    input: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    running_mean: Optional[Tensor] = None,
    running_var: Optional[Tensor] = None,
    use_input_stats: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    r"""Applies Instance Normalization for each channel in each data sample in a
    batch.
    Inputs:
        input: input tensor of shape :math:`(N, C, *)`
        weight: weight tensor of shape :math:`(C)`
        bias: bias tensor of shape :math:`(C)`
        running_mean: running mean tensor of shape :math:`(C)`
        running_var: running variance tensor of shape :math:`(C)`
        use_input_stats: whether to use the mean and variance of the input tensor
        momentum: momentum value for the running mean and variance
        eps: epsilon value for numerical stability
    Returns:
        output tensor of shape :math:`(N, C, *)`
    """

    return InstanceNorm.apply(
        input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps
    )


def bench_instance_norm(rows):
    torch.manual_seed(99)
    x = torch.randn(rows, 16, 128)
    w = torch.randn(16)
    b = torch.randn(16)
    return benchmark.compare_providers(
        f"instance_norm(rows={rows})",
        {
            "torch": lambda: F.instance_norm(x, weight=w, bias=b, use_input_stats=True),
            "triton-riscv": lambda: instance_norm(x, w, b, use_input_stats=True),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [130028, 166435, 211945]:
        bench_instance_norm(rows)
