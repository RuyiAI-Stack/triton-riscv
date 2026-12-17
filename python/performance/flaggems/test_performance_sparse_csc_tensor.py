from pathlib import Path
import sys
import triton.language as tl
import triton
import torch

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


def sparse_csc_tensor(
    ccol_indices, row_indices, values, size, *, dtype=None, device=None
):
    return torch.sparse_csc_tensor(
        _copy_values(ccol_indices.to(torch.int64)),
        _copy_values(row_indices.to(torch.int64)),
        _copy_values(values if dtype is None else values.to(dtype)),
        size,
        device=device or values.device,
    )


def bench_sparse_csc_tensor(rows):
    torch.manual_seed(99)
    idx = torch.arange(rows) % 32
    ptr = torch.arange(rows + 1)
    v = torch.randn(rows, 32)
    size = (32, rows, 32)
    return benchmark.compare_providers(
        f"sparse_csc_tensor(rows={rows})",
        {
            "torch": lambda: torch.sparse_csc_tensor(
                ptr, idx, v, size, dtype=torch.float64
            ),
            "triton-riscv": lambda: sparse_csc_tensor(
                ptr, idx, v, size, dtype=torch.float64
            ),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [5368890, 6872179, 8751290]:
        bench_sparse_csc_tensor(rows)
