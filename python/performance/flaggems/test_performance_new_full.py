from pathlib import Path
import sys
import torch
import math
import triton.language as tl
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


ALL_FLOAT_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
)


ALL_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


def check_dtype(fill_value, dtype, device):
    if isinstance(fill_value, bool):
        if dtype != torch.bool:
            fill_value = int(fill_value)
    elif (
        dtype in ALL_INT_DTYPES
        and (fill_value < torch.iinfo(dtype).min or fill_value > torch.iinfo(dtype).max)
    ) or (
        dtype in ALL_FLOAT_DTYPES
        and not (math.isinf(fill_value) or math.isnan(fill_value))
        and (fill_value < torch.finfo(dtype).min or fill_value > torch.finfo(dtype).max)
    ):
        raise RuntimeError(
            f"value cannot be converted to type {dtype} without overflow"
        )
    if dtype == torch.float64:
        fill_value = torch.tensor(fill_value, dtype=dtype, device=device)
    return fill_value


@triton.jit
def fill_scalar_kernel(
    out_ptr,
    value,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    tl.store(out_ptr + offsets, value, mask=mask)


def fill_scalar_(self, value):
    n_elements = self.numel()
    if n_elements == 0:
        return self

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    fill_scalar_kernel[grid](self, value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return self


def fill_tensor_(self, value):
    if value.ndim != 0:
        raise RuntimeError(
            "fill_ only supports 0-dimension value tensor "
            f"but got tensor with {value.ndim} dimensions."
        )

    n_elements = self.numel()
    if n_elements == 0:
        return self

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    fill_scalar_kernel[grid](self, value.item(), n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return self


def new_full(
    self,
    size,
    fill_value,
    *,
    dtype=None,
    layout=None,
    device=None,
    requires_grad=False,
    pin_memory=False,
):
    if device is None:
        device = self.device
    if dtype is None:
        dtype = self.dtype
    fill_value = check_dtype(fill_value, dtype, device)
    out = torch.empty(size, device=device, dtype=dtype)
    if out.numel() == 0:
        return out
    if isinstance(fill_value, torch.Tensor):
        fill_tensor_(out, fill_value)
    else:
        fill_scalar_(out, fill_value)
    return out


def bench_new_full(shape):
    torch.manual_seed(99)
    fill_value = 3.0
    self = torch.empty(0, dtype=torch.float32, device="cpu")
    return benchmark.compare_providers(
        f"new_full(shape={shape})",
        {
            "torch": lambda: self.new_full(
                shape, fill_value, dtype=torch.float32, device="cpu"
            ),
            "triton-riscv": lambda: new_full(
                self, shape, fill_value, dtype=torch.float32, device="cpu"
            ),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [(1744716, 256), (2233236, 256), (2843887, 256)]:
        bench_new_full(shape)
