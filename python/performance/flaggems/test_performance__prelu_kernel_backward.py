from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import torch.nn.functional as F

import torch
import triton
import triton.language as tl


@triton.jit
def _prelu_backward_kernel(
    g_ptr,
    x_ptr,
    w_ptr,
    gi_ptr,
    contrib_ptr,
    n_elements,
    spatial,
    channels,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    channel = (offsets // spatial) % channels
    w = tl.load(w_ptr + channel, mask=mask, other=0.0)
    tl.store(gi_ptr + offsets, tl.where(x > 0, g, g * w), mask=mask)
    tl.store(contrib_ptr + offsets, tl.where(x < 0, g * x, 0.0), mask=mask)


def _prelu_kernel_backward(*args, **kwargs):
    """grad_input and per-element weight contributions for PReLU
    (aten::_prelu_kernel_backward shape).

    grad_input = x > 0 ? grad_output : grad_output * weight
    contrib = x < 0 ? grad_output * x : 0 (same shape as the input; the
    channel reduction belongs to the higher-level PReLU backward).
    """
    if len(args) >= 3:
        grad_output, x, weight = args[0], args[1], args[2]
    else:
        grad_output = kwargs.get("grad_output")
        x = kwargs.get("self", kwargs.get("x"))
        weight = kwargs.get("weight")
    if grad_output is None or x is None or weight is None:
        raise ValueError(
            "_prelu_kernel_backward expects (grad_output, self, weight) as arguments."
        )
    x_c = x.contiguous()
    g_c = grad_output.to(x.dtype).expand(x.shape).contiguous()
    w = weight.to(x.dtype).reshape(-1).contiguous()
    if x.dim() <= 1:
        # 1-D input: a (1,) weight is shared, a per-element weight indexes
        # the only dimension.
        channels = w.numel() if w.numel() > 1 else 1
        spatial = 1
    else:
        channels = x.size(1)
        spatial = x.numel() // (x.size(0) * channels) if x.numel() and channels else 0
    if w.numel() == 1:
        w = w.expand(channels).contiguous()
    elif w.numel() != channels:
        raise ValueError(
            f"_prelu_kernel_backward: weight has {w.numel()} values for "
            f"{channels} channels"
        )
    grad_input = torch.empty_like(x_c)
    contrib = torch.empty_like(x_c)
    n = x_c.numel()
    if n:
        _prelu_backward_kernel[(triton.cdiv(n, 1024),)](
            g_c, x_c, w, grad_input, contrib, n, spatial, channels, BLOCK=1024
        )
    return grad_input, contrib


def bench__prelu_kernel_backward(rows):
    torch.manual_seed(99)
    x=torch.randn(rows,8,64)
    g=torch.randn_like(x)
    w=torch.randn(8)
    w_view=w.reshape(1,8,1)
    return benchmark.compare_providers(
        f"_prelu_kernel_backward(rows={rows})",
        {
            "torch": lambda: torch.ops.aten._prelu_kernel_backward(g,x,w_view),
            "triton-riscv": lambda: _prelu_kernel_backward(g,x,w),
        },
        rtol=0.0002, atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [267819, 348164, 441901]:
        bench__prelu_kernel_backward(rows)
