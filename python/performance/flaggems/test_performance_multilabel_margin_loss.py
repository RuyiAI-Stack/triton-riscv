from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl

# multilabel_margin_loss, semantics pinned against torch CPU and the
# upstream kernel:
#   loss_i = sum over TARGET SEQUENCE entries j (duplicates count per
#            entry; the sequence ends at the first negative id) of
#            sum over classes d NOT in the target set of
#            relu(1 - x[t[j]] + x[d]),
#   all divided by C.
# The target set is the set of labels in the sequence prefix; entries after
# the first negative are padding and are ignored (they are also exempt from
# the out-of-range check). An empty positive set yields 0.


@triton.jit
def _multilabel_margin_loss_kernel(
    x_ptr,
    t_ptr,
    out_ptr,
    n_lanes,
    c,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lmask = lane < n_lanes
    row = lane // c
    d = lane - row * c
    row_base = row * c

    # stop = first negative entry of the target sequence (c when none).
    stop = tl.zeros([BLOCK], dtype=tl.int32) + c
    for jj in range(c):
        tj = tl.load(t_ptr + row_base + jj, mask=lmask, other=-1).to(tl.int32)
        stop = tl.minimum(stop, tl.where(tj < 0, jj, c))
    member = tl.zeros([BLOCK], dtype=tl.int1)
    for jj in range(c):
        tj = tl.load(t_ptr + row_base + jj, mask=lmask, other=-1).to(tl.int32)
        member = member | (lmask & (jj < stop) & (tj == d.to(tl.int32)))
    xd = tl.load(x_ptr + lane, mask=lmask & (~member), other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for jj in range(c):
        tj = tl.load(t_ptr + row_base + jj, mask=lmask, other=-1).to(tl.int32)
        active = lmask & (~member) & (jj < stop)
        xj = tl.load(x_ptr + row_base + tj, mask=active, other=0.0).to(tl.float32)
        marg = 1.0 - xj + xd
        acc += tl.where(active & (marg > 0.0), marg, 0.0)
    tl.store(out_ptr + lane, acc / c, mask=lmask)


def _prefix_bad_target(t, c):
    n = t.shape[0]
    neg = t < 0
    has_neg = neg.any(dim=1)
    first_neg = torch.where(has_neg, neg.float().argmax(dim=1), torch.full((n,), c))
    idx = torch.arange(c, device=t.device).unsqueeze(0)
    prefix = idx < first_neg.unsqueeze(1)
    return bool((prefix & (t >= c)).any())


def multilabel_margin_loss(self, target, reduction=1):
    """Ranking loss for multilabel targets with negative-id padding."""
    n, c = self.shape
    x = self.contiguous()
    t = target.contiguous()
    if _prefix_bad_target(t, c):
        raise RuntimeError("argument #2 'target' is out of range")
    lanes = n * c
    contrib = torch.empty(lanes, dtype=torch.float32, device=x.device)
    if lanes:
        _multilabel_margin_loss_kernel[(triton.cdiv(lanes, 128),)](
            x, t, contrib, lanes, c, BLOCK=128
        )
    rows = contrib.reshape(n, c).sum(dim=1)
    if reduction == 0:
        return rows.to(x.dtype)
    if reduction == 2:
        return rows.sum().to(x.dtype)
    return (rows.sum() / n).to(x.dtype) if n else rows.sum().to(x.dtype)


def bench_multilabel_margin_loss(scale):
    torch.manual_seed(99)
    x = torch.randn(3 * scale, 4)
    t = torch.full((3 * scale, 4), -1, dtype=torch.long)
    return benchmark.compare_providers(
        f"multilabel_margin_loss(scale={scale})",
        {
            "torch": lambda: torch.nn.functional.multilabel_margin_loss(
                x, t, reduction="none"
            ),
            "triton-riscv": lambda: multilabel_margin_loss(x, t, 0),
        },
        rtol=0.0,
        atol=1e-06,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [7120291, 9113972, 11606074]:
        bench_multilabel_margin_loss(scale)
