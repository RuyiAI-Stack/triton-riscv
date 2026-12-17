import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def fix_kernel_(
    x_ptr,
    n_elements,
    COMPUTE_FP32: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    # fix truncates toward zero (differs from floor on negative inputs).
    # libdevice has no fp16 signature, so the low-precision dtypes compute in
    # fp32; truncation is exact, so no precision is lost.
    if COMPUTE_FP32:
        y = libdevice.trunc(x.to(tl.float32)).to(x.dtype)
    else:
        y = libdevice.trunc(x)

    tl.store(x_ptr + offsets, y, mask=mask)


def fix_(*args, **kwargs):
    x = None
    if len(args) > 0 and isinstance(args[0], torch.Tensor):
        x = args[0]
    else:
        for key in ("input", "self", "x"):
            val = kwargs.get(key, None)
            if isinstance(val, torch.Tensor):
                x = val
                break
    if x is None:
        raise ValueError("fix_: expected a Tensor as the first argument")

    if x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        return torch.ops.aten.fix_(x)

    n_elements = x.numel()
    if n_elements == 0:
        return x

    BLOCK_SIZE = 1024
    COMPUTE_FP32 = x.dtype in (torch.float16, torch.bfloat16)

    if x.is_contiguous():
        n_elements = x.numel()

        def grid(meta):
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        fix_kernel_[grid](
            x, n_elements, BLOCK_SIZE=BLOCK_SIZE, COMPUTE_FP32=COMPUTE_FP32
        )
        return x
    else:
        y = x.contiguous()
        n_elements = y.numel()

        def grid(meta):
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        fix_kernel_[grid](
            y, n_elements, BLOCK_SIZE=BLOCK_SIZE, COMPUTE_FP32=COMPUTE_FP32
        )
        x.copy_(y)
        return x


def check_result(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError("Output shape or dtype differs")
    # Both tensors are gapped views. Compare in bounded blocks without copying them.
    for a, b in zip(actual.view(-1).split(2**20), expected.view(-1).split(2**20)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def restore(x, pattern):
    flat = x.view(-1)
    end = flat.numel() // pattern.numel() * pattern.numel()
    if end:
        flat[:end].view(-1, pattern.numel()).copy_(pattern)
    if end < flat.numel():
        flat[end:].copy_(pattern[: flat.numel() - end])


def bench_fix_(shape):
    # Both providers operate on every fourth element of independent storage.
    x_torch = torch.empty((*shape, 4), device="cpu", dtype=torch.float32)[..., 0]
    x_triton = torch.empty((*shape, 4), device="cpu", dtype=torch.float32)[..., 0]
    pattern = torch.empty(65536, device="cpu", dtype=torch.float32).uniform_(-8.0, 8.0)
    benchmark.compare_providers(
        f"fix_(shape={shape}, stride=4)",
        {
            "torch": lambda: x_torch.fix_(),
            "triton-riscv": lambda: fix_(x_triton),
        },
        check=check_result,
        prepare={
            "torch": lambda: restore(x_torch, pattern),
            "triton-riscv": lambda: restore(x_triton, pattern),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(381681664,), (372736, 1280), (364, 1024, 1536)]:
        bench_fix_(shape)
