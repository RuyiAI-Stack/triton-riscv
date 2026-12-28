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


def _dyn_quant_pack_4bit_weight(
    weights, scales_zeros, bias, block_size, in_features, out_features
):
    _ = block_size
    if in_features <= 0 or in_features % 2:
        raise RuntimeError("in_features must be positive and even")
    pieces = [_copy_values(weights).reshape(-1).to(torch.float32)]
    pieces.append(_copy_values(scales_zeros).reshape(-1).to(torch.float32))
    if bias is not None:
        pieces.append(_copy_values(bias).reshape(-1).to(torch.float32))
    _ = (out_features, in_features)
    return torch.cat(pieces)


def bench__dyn_quant_pack_4bit_weight(rows):
    torch.manual_seed(99)
    w = torch.randint(0, 256, (rows, 128), dtype=torch.uint8)
    s = torch.rand(rows, 8)
    b = torch.randn(rows)
    return benchmark.compare_providers(
        f"_dyn_quant_pack_4bit_weight(rows={rows})",
        {
            "torch": lambda: torch.ops.aten._dyn_quant_pack_4bit_weight(
                w, s, b, 32, 256, rows
            ),
            "triton-riscv": lambda: _dyn_quant_pack_4bit_weight(w, s, b, 32, 256, rows),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [1304213, 1695476, 2151951]:
        bench__dyn_quant_pack_4bit_weight(rows)
