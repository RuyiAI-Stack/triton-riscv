import os

import torch
import triton
import triton.language as tl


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


_ROWS = tl.constexpr(16)
_LANES = tl.constexpr(128)


@triton.jit
def _mv_chunked_kernel(A, B, C, M):
    first_row = tl.program_id(0) * _ROWS
    lanes = tl.arange(0, _LANES)
    # Keep the generic kernel's 128-lane grouping but reduce one contiguous row at a time.
    for n in range(0, _ROWS):
        row = first_row + n
        acc = tl.zeros((_LANES,), dtype=tl.float32)
        for m in range(0, M, _LANES):
            cols = m + lanes
            a = tl.load(A + row * M + cols).to(tl.float32)
            b = tl.load(B + cols).to(tl.float32)
            acc += a * b
        tl.store(C + row, tl.sum(acc, axis=0))


def mv(inp: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    if os.getenv("TRITON_RISCV_K3_MV") == "1":
        from ._k3_rvv_mv import try_k3_mv

        if try_k3_mv(inp, vec, out):
            return out

    inp = inp.resolve_neg()
    vec = vec.resolve_neg()
    block_n, block_m = _ROWS.value, _LANES.value
    if (
        N >= 8 * block_n
        and M > 0
        and N * M < 2**31
        and N % block_n == 0
        and M % block_m == 0
        and inp.device.type == "cpu"
        and vec.device == inp.device
        and inp.dtype == vec.dtype == torch.float16
        and vec.ndim == 1
        and inp.is_contiguous()
        and vec.is_contiguous()
    ):
        _mv_chunked_kernel[(N // block_n,)](inp, vec, out, M)
        return out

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
