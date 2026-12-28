from pathlib import Path
import sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_MAXD = 8


_BLOCK = 1024


@triton.jit
def _copy_flat_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    vals = tl.load(src_ptr + offsets, mask=mask)
    tl.store(dst_ptr + offsets, vals, mask=mask)


@triton.jit
def _copy_strided_kernel(
    src_ptr,
    dst_ptr,
    sizes_ptr,
    strides_ptr,
    ndim,
    numel,
    BLOCK: tl.constexpr,
    MAXD: tl.constexpr,
):
    # Gather into a contiguous destination. The flat logical index is
    # row-major: dim 0 is the MOST significant digit, dim ndim-1 the least.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    rem = offs.to(tl.int64)
    src_off = tl.zeros([BLOCK], dtype=tl.int64)
    for d in tl.static_range(MAXD):
        dd = ndim - 1 - d
        active = dd >= 0
        dd_safe = tl.maximum(dd, 0)
        size_d = tl.load(sizes_ptr + dd_safe)
        stride_d = tl.load(strides_ptr + dd_safe)
        size_safe = tl.where(active, size_d, 1)
        stride_safe = tl.where(active, stride_d, 0)
        idx_d = rem % size_safe
        rem = rem // size_safe
        src_off += idx_d.to(tl.int64) * stride_safe
    vals = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + offs, vals, mask=mask)


def _fw_primal_copy(self: torch.Tensor, level: int) -> torch.Tensor:
    """Fresh copy of ``self`` (``level`` is accepted but unused, as upstream)."""
    if not self.is_contiguous() and self.dim() > _MAXD:
        return self.contiguous()
    numel = self.numel()
    if self.is_contiguous():
        out = torch.empty_like(self)
        if numel == 0:
            return out
        grid = (triton.cdiv(numel, _BLOCK),)
        _copy_flat_kernel[grid](self, out, numel, BLOCK=_BLOCK)
        return out
    out = torch.empty_like(self, memory_format=torch.contiguous_format)
    if numel == 0:
        return out
    sizes = torch.tensor(list(self.shape), dtype=torch.int64, device=self.device)
    strides = torch.tensor(list(self.stride()), dtype=torch.int64, device=self.device)
    ndim = len(self.shape)
    grid = (triton.cdiv(numel, _BLOCK),)
    _copy_strided_kernel[grid](
        self,
        out,
        sizes,
        strides,
        ndim,
        numel,
        BLOCK=_BLOCK,
        MAXD=_MAXD,
    )
    return out


@torch.inference_mode()
def bench_fw_primal_copy(rows, width):
    if width == 64:
        x = torch.randn(rows, width, device="cpu", dtype=torch.float64)
    elif width == 128:
        x = torch.randn(width, rows, device="cpu", dtype=torch.float64).T
    else:
        x = torch.randn(rows, width * 2, device="cpu", dtype=torch.float64)[:, ::2]

    def check_copy(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.data_ptr() != x.data_ptr()
        assert torch.equal(actual, expected)

    return benchmark.compare_providers(
        f"fw_primal_copy(rows={rows}, width={width})",
        {
            "torch": lambda: torch.ops.aten._fw_primal_copy(x, 0),
            "triton-riscv": lambda: _fw_primal_copy(x, 0),
        },
        check=check_copy,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows, width in [
        (3719229, 64),
        (389450, 128),
        (1014668, 192),
    ]:
        bench_fw_primal_copy(rows, width)
