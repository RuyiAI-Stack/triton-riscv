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


def sparse_coo_tensor(
    indices, values, size=None, *, dtype=None, device=None, is_coalesced=None
):
    copied_i = _copy_values(indices.to(torch.int64))
    copied_v = _copy_values(values if dtype is None else values.to(dtype))
    kwargs = {"dtype": copied_v.dtype, "device": device or copied_v.device}
    if is_coalesced is not None:
        kwargs["is_coalesced"] = is_coalesced
    if size is None:
        return torch.sparse_coo_tensor(copied_i, copied_v, **kwargs)
    return torch.sparse_coo_tensor(copied_i, copied_v, size, **kwargs)


def bench_sparse_coo_tensor(rows):
    torch.manual_seed(99)
    idx = torch.arange(rows)
    indices = torch.stack((idx, idx % 32))
    v = torch.randn(rows)
    return benchmark.compare_providers(
        f"sparse_coo_tensor(rows={rows})",
        {
            "torch": lambda: torch.sparse_coo_tensor(indices, v),
            "triton-riscv": lambda: sparse_coo_tensor(indices, v),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [78615095, 100627321, 128142604]:
        bench_sparse_coo_tensor(rows)
