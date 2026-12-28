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


def indices_copy(self):
    return _sparse_indices(self, "indices")


def _indices_copy(self):
    return indices_copy(self)


def bench__indices_copy(rows):
    torch.manual_seed(99)
    idx = torch.arange(rows, dtype=torch.int64)
    coords = torch.stack((idx, idx % 32))
    x = torch.sparse_coo_tensor(coords, torch.ones(rows), (rows, 32), is_coalesced=True)
    return benchmark.compare_providers(
        f"_indices_copy(rows={rows})",
        {
            "torch": lambda: x.indices().clone(),
            "triton-riscv": lambda: _indices_copy(x),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [
        103444736,
        170749184,
        200157696,
    ]:
        bench__indices_copy(rows)
