from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def _hardswish_backward_kernel(g_ptr, x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # Probed on torch CPU: x <= -3 -> 0, x >= 3 -> grad, interior
    # (2x + 3) / 6; the seams themselves were pinned at exactly 0 and 1.
    interior = g * (2.0 * x + 3.0) / 6.0
    res = tl.where(x <= -3.0, 0.0, tl.where(x >= 3.0, g, interior))
    tl.store(out_ptr + offsets, res, mask=mask)


def hardswish_backward(grad_output, self_t):
    shape = torch.broadcast_shapes(grad_output.shape, self_t.shape)
    g = grad_output.expand(shape).contiguous()
    x = self_t.expand(shape).contiguous()
    out = torch.empty(shape, dtype=g.dtype, device=g.device)
    n = out.numel()
    if n:
        _hardswish_backward_kernel[(triton.cdiv(n, 1024),)](g, x, out, n, BLOCK=1024)
    return out


def bench_hardswish_backward(size):
    torch.manual_seed(99)
    dtype = torch.float32
    grad = torch.randn(size, dtype=dtype)
    self_t = torch.randn(size, dtype=dtype) * 5.0
    return benchmark.compare_providers(
        f"hardswish_backward(size={size})",
        {
            "torch": lambda: torch.ops.aten.hardswish_backward(grad, self_t),
            "triton-riscv": lambda: hardswish_backward(grad, self_t),
        },
        rtol=0.0,
        atol=1e-06,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [429984400, 550380032, 700874572]:
        bench_hardswish_backward(size)
