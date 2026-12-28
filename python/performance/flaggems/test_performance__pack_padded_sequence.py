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


def _pack_padded_sequence(input, lengths, batch_first=False):
    seq = input.transpose(0, 1) if batch_first else input
    packed = []
    for t in range(seq.shape[0]):
        alive = lengths > t
        packed.append(seq[t, alive])
    data = torch.cat(packed)
    batch_sizes = torch.tensor(
        [(lengths > t).sum() for t in range(seq.shape[0])], dtype=torch.int64
    )
    return _copy_values(data), batch_sizes


def bench__pack_padded_sequence(rows):
    torch.manual_seed(99)
    x = torch.randn(32, rows, 32)
    lengths = torch.randint(1, 33, (rows,)).sort(descending=True).values
    return benchmark.compare_providers(
        f"_pack_padded_sequence(rows={rows})",
        {
            "torch": lambda: torch.ops.aten._pack_padded_sequence(x, lengths, False),
            "triton-riscv": lambda: _pack_padded_sequence(x, lengths),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [1068420, 1388946, 1762893]:
        bench__pack_padded_sequence(rows)
