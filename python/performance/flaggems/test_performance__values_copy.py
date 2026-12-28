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


def _sparse_indices(tensor, kind):
    if kind == "values":
        return _copy_values(tensor._values() if tensor.is_sparse else tensor.values())
    if kind == "indices":
        return _copy_values(tensor._indices() if tensor.is_sparse else tensor.indices())
    if kind == "crow":
        return _copy_values(tensor.crow_indices())
    if kind == "col":
        return _copy_values(tensor.col_indices())
    if kind == "ccol":
        return _copy_values(tensor.ccol_indices())
    if kind == "row":
        return _copy_values(tensor.row_indices())
    raise KeyError(kind)


def values_copy(self):
    return _sparse_indices(self, "values")


def _values_copy(self):
    return values_copy(self)


def bench__values_copy(rows):
    torch.manual_seed(99)
    idx = torch.arange(rows, dtype=torch.int64)
    coords = torch.stack((idx, idx % 32))
    x = torch.sparse_coo_tensor(
        coords, torch.randn(rows, 128), (rows, 32, 128), is_coalesced=True
    )
    return benchmark.compare_providers(
        f"_values_copy(rows={rows})",
        {
            "torch": lambda: x.values().clone(),
            "triton-riscv": lambda: _values_copy(x),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [
        3336480,
        4907776,
        6322176,
    ]:
        bench__values_copy(rows)
