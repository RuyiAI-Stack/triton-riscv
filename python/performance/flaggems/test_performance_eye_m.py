from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def eye_kernel(
    out_ptr,
    N,
    M,
    BLOCK_i: tl.constexpr,
    BLOCK_j: tl.constexpr,
):
    pid_i = tl.program_id(0)  # block id
    off_i = pid_i * BLOCK_i + tl.arange(0, BLOCK_i)
    mask_i = off_i < N

    pid_j = tl.program_id(1)  # block id
    off_j = pid_j * BLOCK_j + tl.arange(0, BLOCK_j)
    mask_j = off_j < M

    val = tl.where(off_i[:, None] == off_j[None, :], 1.0, 0.0)
    mask = mask_i[:, None] & mask_j[None, :]
    off_ij = off_i[:, None] * M + off_j[None, :]

    tl.store(out_ptr + off_ij, val, mask=mask)


def eye_m(n, m, *, dtype=None, layout=torch.strided, device=None, pin_memory=None):
    """Triton-based implementation of torch.eye_m(n, m)."""
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = "cpu"
    if layout != torch.strided:
        raise ValueError("Currently only strided layout is supported for eye_m.")

    out = torch.empty(
        (n, m),
        dtype=dtype,
        device=device,
        layout=layout,
        pin_memory=pin_memory,
    )
    BLOCK_SIZE = 32
    grid = (triton.cdiv(n, BLOCK_SIZE), triton.cdiv(m, BLOCK_SIZE))

    eye_kernel[grid](
        out,
        n,
        m,
        BLOCK_SIZE,
        BLOCK_SIZE,
    )
    return out


def bench_eye_m(m):
    torch.manual_seed(99)
    n = 5
    dtype = torch.float32
    device = "cpu"
    return benchmark.compare_providers(
        f"eye_m(m={m})",
        {
            "torch": lambda: torch.eye(n, m, dtype=dtype, device=device),
            "triton-riscv": lambda: eye_m(n, m, dtype=dtype, device=device),
        },
        rtol=1e-05,
        atol=1e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for m in [
        132787968,
        107374182,
        164081172,
    ]:
        bench_eye_m(m)
