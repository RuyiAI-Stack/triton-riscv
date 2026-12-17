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


def ccol_indices_copy(self):
    return _sparse_indices(self, "ccol")


def bench_ccol_indices_copy(rows):
    torch.manual_seed(99)
    idx = torch.arange(rows) % 32
    ptr = torch.arange(rows + 1)
    x = torch.sparse_csc_tensor(ptr, idx, torch.randn(rows), size=(32, rows))
    return benchmark.compare_providers(
        f"ccol_indices_copy(rows={rows})",
        {
            "torch": lambda: torch.ops.aten.ccol_indices_copy(x),
            "triton-riscv": lambda: ccol_indices_copy(x),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [323994578, 421192951, 534591053]:
        bench_ccol_indices_copy(rows)
