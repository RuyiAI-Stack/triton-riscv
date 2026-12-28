"""CPU benchmark extracted from python/examples/flaggems/addmv.py."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit(do_not_specialize=["alpha", "beta"])
def addmv_kernel(
    A,
    B,
    Inp,
    Out,
    N,
    M,
    alpha,
    beta,
    stride_an,
    stride_am,
    stride_bm,
    stride_in,
    stride_outn,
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

    acc = tl.sum(acc, axis=1)[:, None]
    Inp_ptrs = Inp + offset_n * stride_in
    inp = tl.load(Inp_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    Out_ptrs = Out + offset_n * stride_outn
    out_block = acc * alpha + inp * beta
    tl.store(Out_ptrs, out_block, mask=n_mask)


def addmv(self, mat, vec, *, beta=1, alpha=1):
    assert mat.shape[1] == vec.shape[0], "incompatible dimensions"
    assert self.shape == () or self.numel() == 1 or self.shape == (mat.shape[0],), (
        "Incompatible self shape"
    )
    N, M = mat.shape
    out = torch.empty((N,), device=mat.device, dtype=mat.dtype)
    self = self.broadcast_to(out.shape)

    BLOCK_N = 32
    BLOCK_M = 32
    grid = (triton.cdiv(N, BLOCK_N),)

    addmv_kernel[grid](
        mat,
        vec,
        self,
        out,
        N,
        M,
        alpha,
        beta,
        mat.stride(0),
        mat.stride(1),
        vec.stride(0),
        self.stride(0),
        out.stride(0),
        BLOCK_N=BLOCK_N,
        BLOCK_M=BLOCK_M,
    )
    return out


def bench_addmv(m, k):
    bias = torch.randint(-3, 4, (m,), dtype=torch.int64)
    a = torch.randint(-3, 4, (m, k), dtype=torch.int64)
    v = torch.randint(-3, 4, (k,), dtype=torch.int64)
    benchmark.compare_providers(
        f"addmv(m={m}, k={k})",
        {
            "torch": lambda: torch.addmv(bias, a, v),
            "triton-riscv": lambda: addmv(bias, a, v),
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
        bench_addmv(*shape)
