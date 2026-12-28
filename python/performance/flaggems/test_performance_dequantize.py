from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def dequantize_kernel(
    x, scale, zero_point, output, n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x_val = tl.load(x + offsets, mask=mask, other=0).to(tl.float32)
    result = (x_val - zero_point) * scale
    tl.store(output + offsets, result, mask=mask)


def dequantize(a):
    """Dequantize a quantized tensor.

    Args:
        a: A quantized tensor (e.g., torch.qint8, torch.quint8)

    Returns:
        A float32 tensor with the dequantized values
    """
    logger.debug("GEMS DEQUANTIZE")

    # Get quantized tensor info
    int_repr = a.int_repr().to(a.device)
    scale = float(a.q_scale())
    zero_point = int(a.q_zero_point())

    output = torch.empty(int_repr.shape, dtype=torch.float32, device=a.device)
    n_elements = output.numel()
    # Power-of-2 block size for coalesced memory access in element-wise dequantization
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    dequantize_kernel[grid](int_repr, scale, zero_point, output, n_elements, BLOCK_SIZE)
    return output


def bench_dequantize(scale):
    torch.manual_seed(99)
    x = torch.randn(4 * scale, 6)
    q8u = torch.quantize_per_tensor(x, 0.05, 128, torch.quint8)
    return benchmark.compare_providers(
        f"dequantize(scale={scale})",
        {
            "torch": lambda: torch.dequantize(q8u),
            "triton-riscv": lambda: dequantize(q8u),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [18414300, 23570304, 30015308]:
        bench_dequantize(scale)
