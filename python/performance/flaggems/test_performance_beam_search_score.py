from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl

# beam_search_score (fused): new_score = old_score + log_prob(token).
# One flat pointwise kernel over log_probs; the 1-D beam_scores vector is
# gathered per row through the index decomposition offs // inner, which is
# exactly the broadcast log_probs + beam_scores.unsqueeze(-1) performs.


@triton.jit
def _beam_search_score_kernel(
    log_probs_ptr,
    beam_scores_ptr,
    out_ptr,
    n_elements,
    inner,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    row = offsets // inner
    lp = tl.load(log_probs_ptr + offsets, mask=mask)
    bs = tl.load(beam_scores_ptr + row, mask=mask)
    tl.store(out_ptr + offsets, lp + bs, mask=mask)


def _broadcast_beam_scores(log_probs, beam_scores):
    # If beam_scores has fewer dimensions, expand it: [batch_size] ->
    # [batch_size, 1] so it broadcasts against [batch_size, vocab_size].
    if beam_scores.dim() < log_probs.dim():
        if beam_scores.dim() == 1:
            beam_scores = beam_scores.unsqueeze(-1)
    return beam_scores


def beam_search_score(log_probs, beam_scores):
    """Compute Beam Search scores by adding cumulative scores with log probs.

    In Beam Search, each candidate's score is computed by adding the
    cumulative log probability with the log probability of the new token.

    Args:
        log_probs: Log probabilities for new tokens, shape
            [batch_size, vocab_size]
        beam_scores: Cumulative beam scores, shape [batch_size] or
            [batch_size, 1]

    Returns:
        Updated beam scores with shape [batch_size, vocab_size]
    """
    beam_scores = _broadcast_beam_scores(log_probs, beam_scores)
    lp = log_probs.contiguous()
    bs = beam_scores.contiguous().reshape(-1)

    out = torch.empty_like(lp)
    n_elements = lp.numel()
    if n_elements == 0:
        return out

    inner = n_elements // bs.numel()
    grid = (triton.cdiv(n_elements, 1024),)
    _beam_search_score_kernel[grid](lp, bs, out, n_elements, inner, BLOCK=1024)
    return out


def beam_search_score_(log_probs, beam_scores):
    """In-place version of beam_search_score.

    Computes Beam Search scores in-place, modifying log_probs directly.
    """
    beam_scores = _broadcast_beam_scores(log_probs, beam_scores)
    lp = log_probs.contiguous()
    bs = beam_scores.contiguous().reshape(-1)

    n_elements = lp.numel()
    if n_elements > 0:
        out = lp if lp is log_probs else torch.empty_like(lp)
        inner = n_elements // bs.numel()
        grid = (triton.cdiv(n_elements, 1024),)
        _beam_search_score_kernel[grid](lp, bs, out, n_elements, inner, BLOCK=1024)
        if out is not log_probs:
            log_probs.copy_(out)
    return log_probs


def bench_beam_search_score(shape):
    dtype = torch.float32
    log_probs = torch.randn(shape, dtype=dtype, device="cpu")
    beam_scores = torch.randn(shape[0], dtype=dtype, device="cpu")
    return benchmark.compare_providers(
        f"beam_search_score(shape={shape})",
        {
            "torch": lambda: log_probs + beam_scores.unsqueeze(-1),
            "triton-riscv": lambda: beam_search_score(log_probs, beam_scores),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (19443712, 32),
        (15288238, 32),
        (23526892, 32),
    ]:
        bench_beam_search_score(shape)
