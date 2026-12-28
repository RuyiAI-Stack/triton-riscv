"""FlagGems CPU benchmark for mv; extracted from mv."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def mv_kernel(
    A,
    B,
    C,
    N,
    M,
    stride_an,
    stride_am,
    stride_bm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offset_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
    offset_m = tl.arange(0, BLOCK_M)[None, :]
    n_mask = offset_n < N
    A_ptrs = A + offset_n * stride_an + offset_m * stride_am
    B_ptrs = B + offset_m * stride_bm
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for m in range(0, M, BLOCK_M):
        m_mask = m + offset_m < M
        a = tl.load(A_ptrs, mask=n_mask & m_mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        acc += a * b
        A_ptrs += BLOCK_M * stride_am
        B_ptrs += BLOCK_M * stride_bm

    acc = tl.sum(acc, axis=1)
    C_ptrs = C + offset_n * stride_cn
    tl.store(C_ptrs, acc[:, None], mask=n_mask)


def mv(inp, vec):
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)

    def grid_fn(meta):
        return (triton.cdiv(N, meta["BLOCK_N"]),)

    mv_kernel[grid_fn](
        inp,
        vec,
        out,
        N,
        M,
        inp.stride(0),
        inp.stride(1),
        vec.stride(0),
        out.stride(0),
        BLOCK_N=128,
        BLOCK_M=128,
    )
    return out


def bench_mv(m, k):
    a = torch.randint(-3, 4, (m, k), dtype=torch.int64)
    v = torch.randint(-3, 4, (k,), dtype=torch.int64)
    benchmark.compare_providers(
        f"mv(m={m}, k={k})",
        {
            "torch": lambda: torch.mv(a, v),
            "triton-riscv": lambda: mv(a, v),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (4096, 40960),
        (12288, 16384),
        (32768, 6144),
    ]:
        bench_mv(*shape)
