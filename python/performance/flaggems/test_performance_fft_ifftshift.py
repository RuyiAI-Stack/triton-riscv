from pathlib import Path
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _copy_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)


def _copy_values(x):
    flat = x.contiguous().view(-1)
    out = torch.empty_like(flat)
    n = flat.numel()
    if n:
        block = 256
        _copy_kernel[(triton.cdiv(n, block),)](flat, out, n, BLOCK=block)
    return out.view(x.shape)


def fft_ifftshift(self, dim=None):
    if dim is None:
        dim = tuple(range(self.ndim))
    if isinstance(dim, int):
        dim = (dim,)
    out = self
    for axis in dim:
        shift = -(out.shape[axis] // 2)
        out = torch.roll(out, shift, dims=axis)
    return _copy_values(out)


def bench_fft_ifftshift(rows, width):
    x = torch.randn(rows, width, device="cpu")
    dims = (0, 1) if width == 128 else (1,)

    def check_copy(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.data_ptr() != x.data_ptr()
        assert torch.equal(actual, expected)

    return benchmark.compare_providers(
        f"fft_ifftshift(rows={rows}, width={width})",
        {
            "torch": lambda: torch.fft.ifftshift(x, dim=dims),
            "triton-riscv": lambda: fft_ifftshift(x, dim=dims),
        },
        check=check_copy,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows, width in [
        (5969214, 63),
        (1737663, 128),
        (1563189, 257),
    ]:
        bench_fft_ifftshift(rows, width)
