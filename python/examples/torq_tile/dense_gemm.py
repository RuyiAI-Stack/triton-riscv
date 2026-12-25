"""Run a dense FP32 or FP16 Triton GEMM on RVV and check it against FP64."""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.triton_shared.riscv import make_standalone_source, run_qemu
from triton.backends.triton_shared.torq_tile import compile_to_elf, enable_rvv


@triton.jit
def dense_gemm(
    A,
    B,
    C,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    NT: tl.constexpr,
):
    i = tl.arange(0, triton.next_power_of_2(M))
    j = tl.arange(0, triton.next_power_of_2(N))
    p = tl.arange(0, triton.next_power_of_2(K))
    aa = i[:, None] * K + p[None, :]
    bb = j[None, :] * K + p[:, None] if NT else p[:, None] * N + j[None, :]
    a = tl.load(A + aa, (i[:, None] < M) & (p[None, :] < K), 0)
    b = tl.load(B + bb, (j[None, :] < N) & (p[:, None] < K), 0)
    r = tl.dot(a, b, input_precision="ieee")
    tl.store(C + i[:, None] * N + j[None, :], r, (i[:, None] < M) & (j[None, :] < N))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("jit", "offline"), default="jit")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--layout", choices=("NN", "NT"), default="NN")
    parser.add_argument(
        "--shape", nargs=3, type=int, default=(3, 5, 4), metavar=("M", "K", "N")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("gemm.elf"), help="offline ELF path"
    )
    args = parser.parse_args()
    m, k, n = args.shape
    if min(m, k, n) < 1:
        parser.error("M, K and N must be positive")

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    a = ((torch.arange(m * k).reshape(m, k) % 13 - 6) / 8).to(dtype)
    b = ((torch.arange(k * n).reshape(k, n) % 7 - 3) / 16).to(dtype)
    if k >= 3:
        # This dot product is 1 with FP32 accumulation and 0 with FP16 accumulation.
        a[0].zero_()
        a[0, :3] = torch.tensor([2048.0, 1.0, -2048.0])
        b[:3, 0] = 1
    expected = (a.double() @ b.double()).to(dtype)
    nt = args.layout == "NT"
    b = b.T.contiguous() if nt else b
    c = torch.full((m, n), -99, dtype=dtype)
    params = dict(M=m, K=k, N=n, NT=nt)
    if args.mode == "jit":
        enable_rvv()
        dense_gemm[(1,)](a, b, c, **params, allow_gemm_fp_contract=True)
        torch.testing.assert_close(c, expected, rtol=0, atol=0)
    else:
        buffers = dict(A=a.flatten(), B=b.flatten(), C=c.flatten())
        source = make_standalone_source(dense_gemm, buffers, constexprs=params)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        elf = compile_to_elf(
            source,
            buffers,
            (1,),
            args.output,
            expected={"C": expected.flatten()},
            atol=0,
            options={"allow_gemm_fp_contract": True},
        )
        run_qemu(elf)
        print(f"ELF: {elf}")
    print(f"PASS {args.mode} {args.dtype} {args.layout} {m}x{k}x{n}")


if __name__ == "__main__":
    main()
