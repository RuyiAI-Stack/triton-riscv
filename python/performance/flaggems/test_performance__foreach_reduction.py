import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as _ld

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_BLOCK = 1024


@triton.jit
def _norm_kernel(
    x_ptr, out_ptr, n, ORD: tl.constexpr, KIND: tl.constexpr, BLOCK: tl.constexpr
):
    acc_s = tl.zeros((1,), tl.float32)
    acc_max = tl.full((BLOCK,), float("-inf"), tl.float32)
    acc_min = tl.full((BLOCK,), float("inf"), tl.float32)
    for i in range(0, n, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = idx < n
        v = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
        a = tl.abs(v)
        if KIND == 0:
            acc_s = acc_s + tl.sum(
                tl.where(m & (v != 0.0), 1.0, 0.0) + tl.zeros((BLOCK,), tl.float32)
            )
        elif KIND == 1:
            acc_max = tl.maximum(acc_max, tl.where(m, a, float("-inf")))
        elif KIND == 2:
            acc_min = tl.minimum(acc_min, tl.where(m, a, float("inf")))
        else:
            acc_s = acc_s + tl.sum(
                tl.where(m, _ld.pow(a, ORD), 0.0) + tl.zeros((BLOCK,), tl.float32)
            )
    if KIND == 1:
        tl.store(out_ptr, tl.max(acc_max, axis=0))
    elif KIND == 2:
        tl.store(out_ptr, tl.min(acc_min, axis=0))
    elif KIND == 0:
        tl.store(out_ptr, tl.sum(acc_s, axis=0))
    else:
        tl.store(out_ptr, _ld.pow(tl.sum(acc_s, axis=0), 1.0 / ORD))


def _flat(tensors):
    out = []
    for t in tensors:
        if isinstance(t, (list, tuple)):
            out.extend(t)
        else:
            out.append(t)
    return out


def _run_list(tensors, kern, out_dtype, **kw):
    results = []
    for t in tensors:
        contig = t if t.is_contiguous() else t.contiguous()
        out = torch.empty((), dtype=out_dtype, device=t.device)
        n = contig.numel()
        kern[(1,)](contig, out, n, BLOCK=_BLOCK, **kw)
        results.append(out)
    return results


def _foreach_norm(self, ord=2, dtype=None):
    tensors = _flat(self)
    if not tensors:
        return []
    out_dtype = dtype if dtype is not None else tensors[0].dtype
    if ord == 0:
        kind, o = 0, 1.0
    elif ord == float("inf"):
        kind, o = 1, 1.0
    elif ord == float("-inf"):
        kind, o = 2, 1.0
    else:
        kind, o = 3, float(ord)
    return _run_list(tensors, _norm_kernel, out_dtype, ORD=o, KIND=kind)


def bench__foreach_reduction(numel, tensors):
    sizes = [numel // tensors] * tensors
    sizes[-1] += numel % tensors
    xs = [
        torch.empty(size, dtype=torch.float32, device="cpu").uniform_(-1.0, 1.0)
        for size in sizes
    ]
    benchmark.compare_providers(
        f"foreach_norm(numel={numel}, tensors={tensors})",
        {
            "torch": lambda: torch._foreach_norm(xs, float("inf")),
            "triton-riscv": lambda: _foreach_norm(xs, float("inf")),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for numel, tensors in [(413138944, 2), (516423680, 4), (619708416, 8)]:
        bench__foreach_reduction(numel, tensors)
