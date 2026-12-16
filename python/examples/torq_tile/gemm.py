"""Compile and check a tiled Triton GEMM on RV64 Linux."""

import argparse
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from triton.backends.triton_shared.riscv import make_standalone_source, run_qemu
from triton.backends.triton_shared.torq_tile import compile_to_elf, enable_rvv


@triton.jit
def gemm(
    A: tl.const,
    B: tl.const,
    D,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NT: tl.constexpr,
    HALF_ACC: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m, grid_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group_width = GROUP_M * grid_n
    first_m = (pid // group_width) * GROUP_M
    group_m = min(grid_m - first_m, GROUP_M)
    within = pid % group_width
    m = (first_m + within % group_m) * BM + tl.arange(0, BM)
    n = (within // group_m) * BN + tl.arange(0, BN)
    dtype = tl.float16 if HALF_ACC else tl.float32
    acc = tl.full((BM, BN), 0, dtype)
    for block in range(triton.cdiv(K, BK)):
        k = block * BK + tl.arange(0, BK)
        a_ptrs = A + m[:, None] * K + k[None, :]
        b_ptrs = B + (
            n[None, :] * K + k[:, None] if NT else k[:, None] * N + n[None, :]
        )
        if M % BM == 0 and K % BK == 0:
            a = tl.load(a_ptrs)
        else:
            a = tl.load(a_ptrs, (m[:, None] < M) & (k[None, :] < K), 0)
        if N % BN == 0 and K % BK == 0:
            b = tl.load(b_ptrs)
        else:
            b = tl.load(b_ptrs, (k[:, None] < K) & (n[None, :] < N), 0)
        acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=dtype)
    out = D + m[:, None] * N + n[None, :]
    if M % BM == 0 and N % BN == 0:
        tl.store(out, acc)
    else:
        tl.store(out, acc, (m[:, None] < M) & (n[None, :] < N))


@lru_cache(maxsize=256)
def launch_config(m, k, n, nt, half_acc=False, block=None, threads=1, fp16=False):
    if min(m, k, n, threads) <= 0:
        raise ValueError("matrix sizes and thread count must be positive")
    if block is None:
        # Larger panels amortize packing on a single core. Smaller panels
        # expose independent output tiles to a team of OpenMP workers.
        depth = min(1024, triton.next_power_of_2(k))
        if threads == 1:
            bm = min(256, triton.next_power_of_2(m))
            bn = min(512, max(1, triton.next_power_of_2(n) // 2))
        elif m <= 128:
            bm, bn = (1, 8) if m == 1 else (8, 16)
            if m > 1 and k <= 128:
                depth = min(64, depth)
        else:
            if m <= 256:
                bm, bn = 16, 64
            else:
                bm, bn = (64 if threads <= 32 or m >= 1024 else 32), 128
                if not fp16:
                    depth = min(depth, 256)
        block = (bm, bn, depth)
    if len(block) != 3 or any(v <= 0 or v & (v - 1) for v in block):
        raise ValueError("BM, BN and BK must each be a positive power of two")
    bm, bn, bk = block
    params = dict(
        M=m, N=n, K=k, BM=bm, BN=bn, BK=bk, GROUP_M=8, NT=nt, HALF_ACC=half_acc
    )
    return (triton.cdiv(m, bm) * triton.cdiv(n, bn),), params


def _launch(a, b, out, nt, grid, params):
    # Pass a contiguous view of the same physical storage for the RV64 ABI.
    # The kernel uses NT to compute the logical strides without copying B.
    return gemm[grid](a, b.T if nt else b, out, **params, allow_gemm_fp_contract=True)


def matmul(a, b, *, output_dtype=None, half_acc=False, block=None):
    """Compute A @ B using the RVV backend and one Triton program per output tile."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected compatible rank-two matrices")
    m, k = a.shape
    n = b.shape[1]
    if (
        a.device.type != "cpu"
        or b.device != a.device
        or not a.is_contiguous()
        or a.dtype != b.dtype
        or a.dtype not in (torch.float16, torch.float32)
    ):
        raise ValueError("expected CPU FP16 or FP32 matrices and contiguous A")
    nt = not b.is_contiguous()
    if nt and not b.T.is_contiguous():
        raise ValueError("B must be contiguous in NN or NT layout")
    if half_acc and a.dtype != torch.float16:
        raise ValueError("FP16 accumulation requires FP16 inputs")
    if output_dtype is not None and output_dtype not in (torch.float16, torch.float32):
        raise ValueError("expected FP16 or FP32 output")
    grid, params = launch_config(
        m,
        k,
        n,
        nt,
        half_acc,
        tuple(block) if block is not None else None,
        threads=torch.get_num_threads(),
        fp16=a.dtype == torch.float16,
    )
    out = torch.empty((m, n), device=a.device, dtype=output_dtype or a.dtype)
    _launch(a, b, out, nt, grid, params)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "jit"))
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--output-dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--output-dir", type=Path, default=Path("rvv-gemm"))
    parser.add_argument(
        "--fp16-acc", action="store_true", help="use native FP16 accumulation"
    )
    parser.add_argument("--layout", choices=("NN", "NT"), default="NN")
    args = parser.parse_args()
    if args.fp16_acc and args.dtype != "fp16":
        parser.error("--fp16-acc requires --dtype fp16")
    dtype = {"fp32": torch.float32, "fp16": torch.float16}
    m, n, k = 13, 29, 21
    bm, bn, bk = 8, 16, 16
    a = ((torch.arange(m * k).reshape(m, k) % 13 - 6) / 8).to(dtype[args.dtype])
    b = ((torch.arange(k * n).reshape(k, n) % 7 - 3) / 16).to(dtype[args.dtype])
    # This column distinguishes a widening reduction from half accumulation.
    a[0, :3] = torch.tensor([2048.0, 1.0, -2048.0])
    a[0, 3:] = 0
    b[:3, 0] = 1
    # Distinguish an FP32 result from a half-rounded value widened at the store.
    a[1, :] = 0
    a[1, :2] = 1
    b[:2, 1] = torch.tensor([1.0, 2.0**-12])
    # The incoming accumulator must participate in the second K block.
    a[2, :] = 0
    a[2, 0], a[2, bk], a[2, bk + 1] = 2048, 1, -2048
    b[0, 2] = b[bk : bk + 2, 2] = 1
    d = torch.full((m, n), float(-99), dtype=dtype[args.output_dtype])
    expected = (a.double() @ b.double()).float().to(d.dtype)
    if args.fp16_acc:
        acc = torch.zeros((m, n), dtype=torch.float16)
        for step in range(k):
            acc = (
                acc.double() + a[:, step : step + 1].double() * b[step].double()
            ).half()
        expected = acc.to(d.dtype)
    nt = args.layout == "NT"
    if nt:
        b = b.T.contiguous().T
    grid, params = launch_config(m, k, n, nt, args.fp16_acc, (bm, bn, bk))
    if args.mode == "jit":
        enable_rvv()
        compiled = _launch(a, b, d, nt, grid, params)
        torch.testing.assert_close(d, expected, atol=0, rtol=0)
        ir_text = compiled.asm["rvvir"]
    else:
        work = args.output_dir.resolve()
        work.mkdir(parents=True, exist_ok=True)
        buffers = {
            "A": a.flatten(),
            "B": (b.T if nt else b).flatten(),
            "D": d.flatten(),
        }
        source = make_standalone_source(gemm, buffers, constexprs=params)
        elf = compile_to_elf(
            source,
            buffers,
            grid,
            work / "gemm.elf",
            expected={"D": expected.flatten()},
            atol=0,
            artifact_dir=work,
            options={"allow_gemm_fp_contract": True},
        )
        run_qemu(elf)
        ir_text = (work / "rvv.mlir").read_text()
    if args.dtype == "fp32":
        symbol = "tqt_run_gemm_1xnbias_clamp_f32_f32_f32_8x3vl_rvv"
    elif args.fp16_acc:
        symbol = "tqt_run_gemm_1xnbias_clamp_f16_f16_f16_8x3vl_rvv"
    else:
        symbol = "tqt_run_gemm_1xnbias_clamp_f32_f32_f16t_8x1vl_rvv"
    if f"call @{symbol}(" not in ir_text:
        raise AssertionError(f"missing selected RVV kernel {symbol}")
    print(
        f"PASS {args.mode} {args.dtype} -> {args.output_dtype}, M={m} N={n} K={k}, {symbol}"
    )


if __name__ == "__main__":
    main()
