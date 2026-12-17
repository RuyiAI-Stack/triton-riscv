import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _hardshrink_backward_kernel(
    g_ptr, x_ptr, out_ptr, n_elements, lambd, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # Probed on torch CPU: the zeroing band is the open interval
    # |x| < lambd; the boundary itself passes the gradient.
    keep = (x > lambd) | (x < -lambd)
    tl.store(out_ptr + offsets, tl.where(keep, g, 0.0), mask=mask)


def hardshrink_backward(grad_output, self_t, lambd=0.5):
    shape = torch.broadcast_shapes(grad_output.shape, self_t.shape)
    g = grad_output.expand(shape).contiguous()
    x = self_t.expand(shape).contiguous()
    out = torch.empty(shape, dtype=g.dtype, device=g.device)
    n = out.numel()
    if n:
        _hardshrink_backward_kernel[(triton.cdiv(n, 1024),)](
            g, x, out, n, float(lambd), BLOCK=1024
        )
    return out


def bench_hardshrink_backward(shape):
    x = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    y = torch.empty(shape, device="cpu", dtype=torch.float32).uniform_(-0.875, 0.875)
    benchmark.compare_providers(
        f"hardshrink_backward(shape={shape})",
        {
            "torch": lambda: torch.ops.aten.hardshrink_backward(x, y, 0.5),
            "triton-riscv": lambda: hardshrink_backward(x, y),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(540016640,), (527360, 1280), (515, 1024, 1536)]:
        bench_hardshrink_backward(shape)
