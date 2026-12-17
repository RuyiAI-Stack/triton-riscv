from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def l1_loss_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    x32 = x.to(tl.float32)
    y32 = y.to(tl.float32)
    loss = tl.abs(x32 - y32)

    tl.store(out_ptr + offsets, loss.to(x.dtype), mask=mask)


def l1_loss(x, y, reduction="mean"):
    if not x.dtype.is_floating_point or (
        isinstance(y, torch.Tensor) and not y.dtype.is_floating_point
    ):
        raise NotImplementedError(
            "mean(): could not infer output dtype for integer inputs"
        )
    if isinstance(y, torch.Tensor):
        x, y = torch.broadcast_tensors(x, y)
    if x.dtype == torch.float64:
        return torch.nn.functional.l1_loss(x, y, reduction=reduction)

    if reduction not in ("none", "mean", "sum"):
        raise ValueError("reduction must be one of 'none', 'mean', or 'sum'")
    x_c = x.contiguous()
    y_c = y.contiguous()
    out = torch.empty_like(x_c)
    n_elements = x_c.numel()
    if n_elements == 0:
        return (
            out.mean()
            if reduction == "mean"
            else (out.sum() if reduction == "sum" else out)
        )

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    l1_loss_kernel[grid](x_c, y_c, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if reduction == "mean":
        return out.mean()
    if reduction == "sum":
        return out.sum()
    return out


def bench_l1_loss(size):
    torch.manual_seed(99)
    reduction = "mean"
    x = torch.randn(size) * 3.0
    y = torch.randn(size) * 3.0
    return benchmark.compare_providers(
        f"l1_loss(size={size})",
        {
            "torch": lambda: torch.nn.functional.l1_loss(x, y, reduction=reduction),
            "triton-riscv": lambda: l1_loss(x, y, reduction=reduction),
        },
        rtol=1e-05,
        atol=1e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [174010954, 222734021, 283637855]:
        bench_l1_loss(size)
