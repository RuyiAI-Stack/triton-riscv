from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def one_hot_kernel(
    index_ptr,
    out_ptr,
    num_classes,
    numel,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)

    row_start = pid * BLOCK_M
    row_offsets = row_start + tl.arange(0, BLOCK_M)
    row_mask = row_offsets < numel

    target_classes = tl.load(index_ptr + row_offsets, mask=row_mask, other=0)

    for col_st in range(0, num_classes, BLOCK_N):
        col_offsets = col_st + tl.arange(0, BLOCK_N)
        col_mask = col_offsets < num_classes
        result = target_classes[:, None] == col_offsets[None, :]
        result = result.to(tl.int64)
        offs_2d = row_offsets[:, None] * num_classes + col_offsets[None, :]
        tl.store(
            out_ptr + offs_2d,
            result,
            mask=row_mask[:, None] & col_mask[None, :],
        )


def one_hot(tensor: torch.Tensor, num_classes: int = -1) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    numel = tensor.numel()
    if num_classes == -1:
        num_classes = int(tensor.max().item()) + 1

    out = torch.empty(
        (*tensor.shape, num_classes), device=tensor.device, dtype=torch.int64
    )
    BLOCK_N = triton.next_power_of_2(num_classes)
    BLOCK_N = min(BLOCK_N, 128)
    BLOCK_M = 32

    grid = (triton.cdiv(numel, BLOCK_M),)

    one_hot_kernel[grid](
        tensor,
        out,
        num_classes,
        numel,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return out


def bench_one_hot(shape):
    torch.manual_seed(99)
    x = torch.randint(0, 10, shape, device="cpu")
    num_classes = int(x.max().item()) + 1
    return benchmark.compare_providers(
        f"one_hot(shape={shape})",
        {
            "torch": lambda: torch.nn.functional.one_hot(x, num_classes),
            "triton-riscv": lambda: one_hot(x, num_classes),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(16777216,), (21474836,), (27346862,)]:
        bench_one_hot(shape)
