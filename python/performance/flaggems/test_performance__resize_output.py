from pathlib import Path
from typing import List
import math
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _resize_copy_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    vals = tl.load(src_ptr + offsets, mask=mask)
    tl.store(dst_ptr + offsets, vals, mask=mask)


def _resize_output(inp: torch.Tensor, size: List[int], device: torch.device):
    """Fresh tensor of ``size`` on ``device`` holding the first min(old, new) elements."""
    old_numel = inp.numel()
    new_numel = 1
    for s in size:
        new_numel *= s
    if new_numel == old_numel and inp.device == device:
        return inp.reshape(size)
    out = torch.empty(size, dtype=inp.dtype, device=device)
    copy_numel = min(old_numel, new_numel)
    if copy_numel > 0:
        inp_flat = inp.reshape(-1)[:copy_numel]
        out_flat = out.reshape(-1)[:copy_numel]
        grid = (triton.cdiv(copy_numel, 1024),)
        _resize_copy_kernel[grid](inp_flat, out_flat, copy_numel, BLOCK=1024)
    return out


def bench__resize_output(rows, width):
    x = torch.randn(rows, width, device="cpu")
    size = (rows, width - max(1, width // 4))
    num_out = math.prod(size)

    def check_copy(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.data_ptr() != x.data_ptr()
        assert torch.equal(actual, expected)

    return benchmark.compare_providers(
        f"_resize_output(rows={rows}, width={width})",
        {
            "torch": lambda: x.flatten()[:num_out].clone().view(size),
            "triton-riscv": lambda: _resize_output(x, size, x.device),
        },
        check=check_copy,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows, width in [
        (15192820, 40),
        (5642690, 96),
        (3418203, 160),
    ]:
        bench__resize_output(rows, width)
