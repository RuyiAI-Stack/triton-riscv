from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch

import triton.language as tl
import triton

# From python/examples/flaggems/detach_copy.py.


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


def _unique_rows(rows, sorted_rows=True):
    n, cols = rows.shape
    if n == 0:
        return (
            rows,
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
        )
    order = torch.arange(n)
    if sorted_rows:
        keys = rows.detach().cpu()
        order = sorted(range(n), key=lambda i: tuple(keys[i].tolist()))
        order = torch.tensor(order, dtype=torch.long, device=rows.device)
    ordered = _copy_values(rows.index_select(0, order))
    keep = [0]
    for i in range(1, n):
        if not torch.equal(ordered[i], ordered[i - 1]):
            keep.append(i)
    keep_t = torch.tensor(keep, device=rows.device)
    unique = _copy_values(ordered.index_select(0, keep_t))
    inverse = torch.empty(n, dtype=torch.int64, device=rows.device)
    counts = torch.zeros(unique.shape[0], dtype=torch.int64, device=rows.device)
    cursor = 0
    for pos in range(n):
        if pos in keep[1:]:
            cursor += 1
        inverse[order[pos]] = cursor
        counts[cursor] += 1
    return unique, inverse, counts


def unique_dim(input, dim=0, sorted=True, return_inverse=False, return_counts=False):
    moved = torch.movedim(input, dim, 0).contiguous()
    rows = moved.reshape(moved.shape[0], -1)
    unique_rows, inverse, counts = _unique_rows(rows, sorted_rows=sorted)
    shape = (unique_rows.shape[0],) + moved.shape[1:]
    values = torch.movedim(unique_rows.view(shape), 0, dim)
    if return_inverse and return_counts:
        return values, inverse, counts
    if return_inverse:
        return values, inverse
    if return_counts:
        return values, counts
    return values


def bench_unique_dim(rows):
    torch.manual_seed(99)
    x = torch.randint(0, 4, (rows, 4))
    return benchmark.compare_providers(
        f"unique_dim(rows={rows})",
        {
            "torch": lambda: torch.unique(
                x, dim=0, sorted=True, return_inverse=True, return_counts=True
            ),
            "triton-riscv": lambda: unique_dim(x, 0, True, True, True),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [275484, 352619, 449038]:
        bench_unique_dim(rows)
