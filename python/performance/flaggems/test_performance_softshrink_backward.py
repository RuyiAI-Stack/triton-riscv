from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def _softshrink_backward_kernel(
    g_ptr, x_ptr, out_ptr, n_elements, lambd, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # Same probed contract as hardshrink_backward: |x| == lambd passes.
    keep = (x > lambd) | (x < -lambd)
    tl.store(out_ptr + offsets, tl.where(keep, g, 0.0), mask=mask)


def softshrink_backward(grad_output, self_t, lambd=0.5):
    shape = torch.broadcast_shapes(grad_output.shape, self_t.shape)
    g = grad_output.expand(shape).contiguous()
    x = self_t.expand(shape).contiguous()
    out = torch.empty(shape, dtype=g.dtype, device=g.device)
    n = out.numel()
    if n:
        _softshrink_backward_kernel[(triton.cdiv(n, 1024),)](
            g, x, out, n, float(lambd), BLOCK=1024
        )
    return out


def bench_softshrink_backward(size):
    torch.manual_seed(99)
    dtype = torch.float32
    grad = torch.randn(size, dtype=dtype)
    self_t = torch.randn(size, dtype=dtype) * 2.0
    return benchmark.compare_providers(
        f"softshrink_backward(size={size})",
        {
            "torch": lambda: torch.ops.aten.softshrink_backward(grad, self_t, 0.5),
            "triton-riscv": lambda: softshrink_backward(grad, self_t),
        },
        rtol=0.0,
        atol=1e-06,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [650832382, 833065448, 1060856782]:
        bench_softshrink_backward(size)
