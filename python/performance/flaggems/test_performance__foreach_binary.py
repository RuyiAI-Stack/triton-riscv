import sys
from pathlib import Path

import triton
import triton.language as tl
import triton.language.extra.libdevice as _ld
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_BLOCK = 1024


@triton.jit
def _pair_kernel(x_ptr, y_ptr, o_ptr, alpha, n, OP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < n
    x = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + idx, mask=m, other=0.0).to(tl.float32)
    if OP == 0:
        r = x + alpha * y
    elif OP == 1:
        r = x - alpha * y
    elif OP == 2:
        r = x * y
    elif OP == 3:
        r = x / y
    elif OP == 4:
        r = tl.minimum(x, y)
    elif OP == 5:
        r = tl.maximum(x, y)
    elif OP == 6:
        r = tl.maximum(x, y)
    elif OP == 7:
        r = tl.minimum(x, y)
    elif OP == 8:
        r = _ld.pow(x, y)
    else:  # COPY
        r = y
    tl.store(o_ptr + idx, r.to(o_ptr.dtype.element_ty), mask=m)


def _contig(t):
    return t if t.is_contiguous() else t.contiguous()


def _run_pair(x, y, op, alpha, inplace):
    """One (self, other) pair; ``y`` is a tensor here (List/Tensor overload)."""
    if y.shape != x.shape:
        y = y.expand(x.shape)
    yc = _contig(y)
    if inplace and not x.is_contiguous():
        staging = _run_pair(x.contiguous(), y, op, alpha, inplace=False)
        x.copy_(staging)
        return x
    xc = _contig(x)
    dst = x if inplace else torch.empty_like(x)
    dstc = dst if dst.is_contiguous() else torch.empty(x.shape, dtype=x.dtype)
    n = xc.numel()
    if n:
        _pair_kernel[(triton.cdiv(n, _BLOCK),)](
            xc.view(-1),
            yc.view(-1),
            dstc.view(-1),
            float(alpha),
            n,
            OP=op,
            BLOCK=_BLOCK,
        )
    if dstc is not dst:
        dst.copy_(dstc)
    return dst


def _apply_list(xs, ys, op, alpha, inplace):
    outs = [_run_pair(x, y, op, alpha, inplace) for x, y in zip(xs, ys)]
    return None if inplace else outs


def foreach_add(xs, ys):
    return _apply_list(xs, ys, 0, 1.0, False)


def bench__foreach_binary(numel, tensors):
    sizes = [numel // tensors] * tensors
    sizes[-1] += numel % tensors
    xs = [
        torch.empty(size, dtype=torch.float32, device="cpu").uniform_(-1.0, 1.0)
        for size in sizes
    ]
    ys = [
        torch.empty(size, dtype=torch.float32, device="cpu").uniform_(-1.0, 1.0)
        for size in sizes
    ]
    benchmark.compare_providers(
        f"foreach_add.List(numel={numel}, tensors={tensors})",
        {
            "torch": lambda: torch._foreach_add(xs, ys),
            "triton-riscv": lambda: foreach_add(xs, ys),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for numel, tensors in [(548405248, 2), (685506560, 4), (822607872, 8)]:
        bench__foreach_binary(numel, tensors)
