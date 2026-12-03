import torch
import triton
import triton.language as tl

# cudnn_ctc_loss: the cuDNN-style CTC loss that eagerly materializes the
# gradient of log_probs alongside the per-sample losses.
#
# The forward is the standard log-domain alpha recursion over the
# blank-interleaved label lattice (fp64, 3-way max-subtraction log-sum-exp),
# one kernel launch per timestep. The backward runs the matching beta
# recursion and combines
#   grad[t, n, c] = exp(lp[t, n, c]) - P(z_t = c)
# on the frames below each sample's input length (zero elsewhere).
#
# cuDNN contract, unlike aten's _ctc_loss: an infeasible alignment (the
# label sequence cannot fit into input_len steps) reports a zero loss and a
# zero gradient; only the empty-input/empty-target combination is infinite.
# zero_infinity is accepted for schema compatibility only and never changes
# the output. The gradient of the padded time steps (t >= input_lengths)
# stays zero.
#
# The beta sweep runs on the host in vectorized torch (a T-loop of
# (N, states, 3) logsumexp reductions): chained dependent kernel launches
# exposed an execution-order race on this CPU backend, and the sweep is
# only O(T * N * states). The O(T * N * C * states) combine runs in the
# Triton kernel below, one program lane per (t, n, c) output element, so
# every output is written by exactly one program and the reduction is
# deterministic regardless of the `deterministic` flag. All math is fp64.

_NEG_INF = float("-inf")


@triton.jit
def _cudnn_ctc_loss_alpha_init_kernel(
    lp_ptr,
    tg_ptr,
    tl_ptr,
    alpha_ptr,
    n_lanes,
    states,
    seq,
    c,
    blank,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lmask = lane < n_lanes
    n = lane // states
    s = lane - n * states
    tl_n = tl.load(tl_ptr + n, mask=lmask, other=0).to(tl.int64)
    has_target = lmask & (tl_n > 0)

    blank_lp = tl.load(lp_ptr + n * c + blank, mask=lmask, other=-float("inf")).to(
        tl.float64
    )
    first = tl.load(tg_ptr + n * seq, mask=has_target, other=0).to(tl.int64)
    first_lp = tl.load(lp_ptr + n * c + first, mask=has_target, other=-float("inf")).to(
        tl.float64
    )

    # State 0 (blank) and state 1 (first label) carry the initial mass.
    res = tl.where(s == 0, blank_lp, -float("inf"))
    res = tl.where((s == 1) & has_target, first_lp, res)
    tl.store(alpha_ptr + n * states + s, res, mask=lmask)


@triton.jit
def _cudnn_ctc_loss_alpha_step_kernel(
    lp_ptr,
    tg_ptr,
    tl_ptr,
    prev_ptr,
    cur_ptr,
    n_lanes,
    t,
    n_batch,
    c,
    seq,
    states,
    blank,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lmask = lane < n_lanes
    n = lane // states
    s = lane - n * states

    # label(s): even -> blank; odd -> targets[n, (s-1)//2]. Lanes past the
    # sample's target length read the blank probability instead of padding.
    tl_n = tl.load(tl_ptr + n, mask=lmask, other=0).to(tl.int64)
    odd = (s % 2) == 1
    lab_idx = (s - 1) // 2
    lab = tl.where(
        odd,
        tl.load(
            tg_ptr + n * seq + lab_idx,
            mask=lmask & odd & (lab_idx < tl_n),
            other=blank,
        ).to(tl.int64),
        blank,
    )
    lab2_idx = (s - 3) // 2
    lab2 = tl.where(
        (s % 2) == 1,
        tl.load(
            tg_ptr + n * seq + lab2_idx,
            mask=lmask & (s >= 3) & (lab2_idx < tl_n),
            other=-1,
        ).to(tl.int64),
        blank,
    )
    # The skip transition s-2 -> s only exists when the two labels differ.
    allow2 = lmask & (s >= 2) & (lab != lab2)

    prev = prev_ptr + n * states
    a0 = tl.load(prev + s, mask=lmask, other=-float("inf")).to(tl.float64)
    a1 = tl.load(prev + s - 1, mask=lmask & (s >= 1), other=-float("inf")).to(
        tl.float64
    )
    a2 = tl.load(prev + s - 2, mask=allow2, other=-float("inf")).to(tl.float64)

    # 3-way log-sum-exp with the max-subtraction trick.
    m = tl.maximum(tl.maximum(a0, a1), a2)
    se = tl.exp(a0 - m) + tl.exp(a1 - m) + tl.exp(a2 - m)
    r = tl.where(m == -float("inf"), -float("inf"), m + tl.log(se))

    lp = tl.load(
        lp_ptr + (t * n_batch + n) * c + lab, mask=lmask, other=-float("inf")
    ).to(tl.float64)
    res = tl.where(lmask, r + lp, -float("inf"))
    tl.store(cur_ptr + n * states + s, res, mask=lmask)


@triton.jit
def _cudnn_ctc_loss_grad_kernel(
    alpha_ptr,
    beta_ptr,
    lab_ptr,
    lp_ptr,
    nll_ptr,
    il_ptr,
    tlen_ptr,
    aligned_ptr,
    out_ptr,
    n_lanes,
    n_batch,
    c,
    states,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lmask = lane < n_lanes
    cc = lane % c
    tn = lane // c
    n = tn % n_batch
    t = tn // n_batch
    base = (t * n_batch + n) * states

    # P(z_t = c) = sum over states whose label is c of exp(alpha + beta),
    # renormalized by the likelihood; two passes with the max-subtraction
    # trick so the log-sum-exp stays stable.
    m = tl.zeros([BLOCK], dtype=tl.float64) + -float("inf")
    for s in range(states):
        lab = tl.load(lab_ptr + n * states + s, mask=lmask, other=-1).to(tl.int64)
        match = lmask & (lab == cc)
        a = tl.load(alpha_ptr + base + s, mask=match, other=-float("inf")).to(
            tl.float64
        )
        b = tl.load(beta_ptr + base + s, mask=match, other=-float("inf")).to(tl.float64)
        m = tl.maximum(m, tl.where(match, a + b, -float("inf")))
    acc = tl.zeros([BLOCK], dtype=tl.float64)
    for s in range(states):
        lab = tl.load(lab_ptr + n * states + s, mask=lmask, other=-1).to(tl.int64)
        match = lmask & (lab == cc)
        a = tl.load(alpha_ptr + base + s, mask=match, other=-float("inf")).to(
            tl.float64
        )
        b = tl.load(beta_ptr + base + s, mask=match, other=-float("inf")).to(tl.float64)
        acc += tl.where(match & (m > -float("inf")), tl.exp((a + b) - m), 0.0)
    nll_n = tl.load(nll_ptr + n, mask=lmask, other=0.0).to(tl.float64)
    tlen_n = tl.load(tlen_ptr + n, mask=lmask, other=0).to(tl.int64)
    p = tl.where(m == -float("inf"), 0.0, tl.exp(m + tl.log(acc) + nll_n))
    # An empty label sequence has no state to accumulate posterior mass
    # into, so its gradient keeps the exp(log_probs) seed untouched.
    p = tl.where(tlen_n > 0, p, 0.0)
    sm = tl.exp(
        tl.load(lp_ptr + (t * n_batch + n) * c + cc, mask=lmask, other=0.0).to(
            tl.float64
        )
    )
    il_n = tl.load(il_ptr + n, mask=lmask, other=0).to(tl.int64)
    aligned = tl.load(aligned_ptr + n, mask=lmask, other=0) != 0
    # cuDNN writes the gradient only on the frames below the sample's input
    # length, and only when an alignment exists; everything else is zero.
    res = tl.where((t < il_n) & aligned, sm - p, 0.0)
    tl.store(out_ptr + lane, res.to(out_ptr.dtype.element_ty), mask=lmask)


def cudnn_ctc_loss(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    blank=0,
    deterministic=True,
    zero_infinity=False,
):
    """cuDNN-style CTC loss with the eagerly materialized gradient.

    Returns (neg_log_likelihood (N,), grad (T, N, C)) for the summed loss
    (unit upstream gradient). Infeasible alignments report a zero loss and
    a zero gradient; `zero_infinity` is accepted for schema compatibility
    only. `deterministic` is accepted as well: every output element is
    written by exactly one program, so the reduction is deterministic
    regardless.
    """
    # cuDNN rejects these combinations up front; the kernels below would
    # otherwise read out of bounds.
    if log_probs.ndim != 3:
        raise RuntimeError(
            "Expected 3-dimensional tensor, but got "
            f"{log_probs.ndim}-dimensional tensor for argument #1 'log_probs'"
        )
    if not torch.is_floating_point(log_probs):
        raise RuntimeError(f'"cudnn_ctc_loss" not implemented for {log_probs.dtype}')
    if log_probs.dtype != torch.float32:
        raise RuntimeError(
            "Expected tensor for argument #1 'log_probs' to have scalar type "
            f"Float; but got {log_probs.dtype} instead"
        )
    if blank != 0:
        raise RuntimeError("blank must be label 0 for cudnn_ctc_loss")

    lp = log_probs.contiguous()
    t_max, n, c = lp.shape
    if t_max == 0:
        raise RuntimeError("Expected log_probs to have a positive time dimension")
    if n == 0:
        raise RuntimeError("Expected log_probs to have a positive batch dimension")

    if targets.ndim not in (1, 2):
        raise RuntimeError(
            "Expected 1- or 2-dimensional tensor, but got "
            f"{targets.ndim}-dimensional tensor for argument #2 'targets'"
        )
    if targets.dtype != torch.int32:
        raise RuntimeError(
            "Expected tensor for argument #2 'targets' to have scalar type "
            f"Int; but got {targets.dtype} instead"
        )

    il = torch.as_tensor(input_lengths, dtype=torch.long, device=lp.device).reshape(-1)
    tlen = torch.as_tensor(target_lengths, dtype=torch.long, device=lp.device).reshape(
        -1
    )
    if il.numel() != n or tlen.numel() != n:
        raise RuntimeError(
            "input_lengths/target_lengths need to have size to match batch_size"
        )

    if targets.ndim == 1:
        # Flat concatenated targets (cuDNN's own convention): rebuild the
        # padded (N, S) layout the kernels index.
        total = int(tlen.sum().item())
        if total != targets.numel():
            raise RuntimeError(
                "cudnn_ctc_loss expected sum(target_lengths) to equal "
                f"targets.numel(), but got {total} and {targets.numel()}"
            )
        seq = int(tlen.max().item())
        padded = torch.zeros(n, seq, dtype=torch.int32, device=lp.device)
        offset = 0
        for i in range(n):
            length = int(tlen[i].item())
            padded[i, :length] = targets[offset : offset + length]
            offset += length
        targets = padded
    else:
        targets = targets.contiguous()
        seq = targets.shape[1]

    max_target = int(tlen.max().item())
    if seq < max_target:
        raise RuntimeError(
            f"Expected tensor to have size at least {max_target} at "
            f"dimension 1, but got size {seq} for argument #2 'targets'"
        )
    if targets.numel():
        label_min = int(targets.min().item())
        label_max = int(targets.max().item())
        if label_min < 0 or label_max >= c:
            raise RuntimeError(
                "cudnn_ctc_loss expected targets to be in the range "
                f"[0, {c}), but got [{label_min}, {label_max}]"
            )
    if int(il.max().item()) > t_max or int(il.min().item()) < 0:
        raise RuntimeError("input_lengths must be in [0, T]")
    if int(tlen.min().item()) < 0:
        raise RuntimeError("target_lengths must be non-negative")

    dev = lp.device
    states = 2 * max_target + 1

    # Forward: log-domain alpha DP. Internal layout is (T, N, states): each
    # timestep plane is contiguous, so the kernels index a plane as a dense
    # (N, states) buffer.
    alpha = torch.full((t_max, n, states), _NEG_INF, dtype=torch.float64, device=dev)
    lanes = n * states
    grid = (triton.cdiv(lanes, 256),)
    _cudnn_ctc_loss_alpha_init_kernel[grid](
        lp, targets, tlen, alpha, lanes, states, seq, c, blank, BLOCK=256
    )
    for t in range(1, t_max):
        _cudnn_ctc_loss_alpha_step_kernel[grid](
            lp,
            targets,
            tlen,
            alpha[t - 1],
            alpha[t],
            lanes,
            t,
            n,
            c,
            seq,
            states,
            blank,
            BLOCK=256,
        )

    # Final-state extraction: loss_n = -logsumexp over the sample's two
    # final states (2*tl_n and 2*tl_n - 1) at t = il_n - 1, under the cuDNN
    # contract (infeasible -> 0, empty input + empty target -> inf, empty
    # target -> 0).
    rows = torch.arange(n, device=dev)
    term_t = torch.clamp(il - 1, min=0)
    a_last = alpha[term_t, rows, 2 * tlen]
    idx_prev = torch.clamp(2 * tlen - 1, min=0)
    a_prev = torch.where(
        tlen >= 1, alpha[term_t, rows, idx_prev], torch.full_like(a_last, _NEG_INF)
    )
    lse = torch.logsumexp(torch.stack([a_last, a_prev], dim=1), dim=1)
    loss = torch.where(
        il <= 0,
        torch.where(
            tlen == 0, torch.full_like(lse, float("inf")), torch.zeros_like(lse)
        ),
        torch.where(
            tlen == 0,
            torch.zeros_like(lse),
            torch.where(lse == _NEG_INF, torch.zeros_like(lse), -lse),
        ),
    )
    # A finite terminal alpha means at least one alignment exists; the eager
    # gradient is seeded with exp(log_probs) only then (an empty label
    # sequence keeps the seed because its terminal state is always alive).
    aligned = (il > 0) & (torch.maximum(a_last, a_prev) > _NEG_INF)

    # Backward: host beta sweep over the reversed lattice.
    #   beta[il-1, s] = 0 on the two final states,
    #   beta[t, s]    = logsumexp over s' in {s, s+1, s+2} (the s+2 skip
    #                   only when label(s+2) != label(s)) of
    #                   beta[t+1, s'] + lp[t+1, label(s')].
    labels = torch.zeros(n, states, dtype=torch.long, device=dev)
    labels[:, 0::2] = blank
    labels[:, 1::2] = targets.to(torch.long)[:, : states // 2]
    skip = torch.zeros(n, 1, states, dtype=torch.bool, device=dev)
    if states > 2:
        skip[:, 0, 1 : states - 2] = labels[:, 3:states] != labels[:, 1 : states - 2]

    beta = torch.full((t_max, n, states), _NEG_INF, dtype=torch.float64, device=dev)
    for i in range(n):
        if int(il[i]) > 0:
            beta[int(il[i]) - 1, i, 2 * int(tlen[i])] = 0.0
            if int(tlen[i]) >= 1:
                beta[int(il[i]) - 1, i, 2 * int(tlen[i]) - 1] = 0.0
    lp64 = lp.to(torch.float64)
    lp_state = lp64.gather(2, labels.expand(t_max, n, states))
    max_il = int(il.max().item())
    for t in range(max_il - 2, -1, -1):
        nxt = beta[t + 1]  # (N, states)
        t0 = nxt + lp_state[t + 1]
        t1 = torch.full_like(t0, _NEG_INF)
        t1[:, :-1] = nxt[:, 1:] + lp_state[t + 1][:, 1:]
        t2 = torch.full_like(t0, _NEG_INF)
        t2[:, :-2] = torch.where(
            skip[:, 0, : states - 2], nxt[:, 2:] + lp_state[t + 1][:, 2:], t2[:, :-2]
        )
        stacked = torch.stack([t0, t1, t2], dim=-1)
        new_beta = torch.logsumexp(stacked, dim=-1)
        # Samples whose own input ends at t + 1 keep their seed plane (the
        # per-sample loop bound): the sweep must not recurse past it.
        is_seed_plane = (il - 1 == t).unsqueeze(1)
        beta[t] = torch.where(is_seed_plane, beta[t], new_beta)

    # Combine: grad[t, n, c] = exp(lp) - P(z_t = c) on the valid frames.
    grad = torch.empty(t_max, n, c, dtype=lp.dtype, device=dev)
    combine_lanes = t_max * n * c
    _cudnn_ctc_loss_grad_kernel[(triton.cdiv(combine_lanes, 256),)](
        alpha,
        beta,
        labels,
        lp,
        loss,
        il,
        tlen,
        aligned.to(torch.long),
        grad,
        combine_lanes,
        n,
        c,
        states,
        BLOCK=256,
    )
    return loss.to(torch.float32), grad
