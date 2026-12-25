"""Benchmark tiled Triton GEMM against torq-tile torch.mm on SG2044."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

SHAPES = (
    (1, 512, 512),
    (32, 512, 512),
    (33, 127, 97),
    (128, 128, 128),
    (128, 512, 256),
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
)


def sample(call, count):
    start = time.perf_counter_ns()
    for _ in range(count):
        call()
    return (time.perf_counter_ns() - start) * 1e-6 / count


def compile_modules(args):
    import triton
    from triton.backends.triton_shared.riscv import make_standalone_source
    from triton.backends.triton_shared.torq_tile import enable_rvv
    from triton.backends.triton_shared.torq_tile.compiler import TARGET

    from gemm import gemm, launch_config

    enable_rvv()
    for m, k, n in [args.shape] if args.shape else SHAPES:
        for dtype in args.dtype:
            for layout in ("NN", "NT"):
                nt = layout == "NT"
                directory = (
                    args.modules / f"t{args.threads}" / f"{dtype}-{m}-{k}-{n}" / layout
                )
                typestr = "*fp32" if dtype == "float32" else "*fp16"
                grid, params = launch_config(
                    m,
                    k,
                    n,
                    nt,
                    block=tuple(args.block) if args.block else None,
                    threads=args.threads,
                    fp16=dtype == "float16",
                )
                source = make_standalone_source(
                    gemm,
                    {},
                    constexprs=params,
                    signature={
                        "A": "*k" + typestr[1:],
                        "B": "*k" + typestr[1:],
                        "D": typestr,
                    },
                )
                module = triton.compile(
                    source, target=TARGET, options={"allow_gemm_fp_contract": True}
                )
                ir = module.asm["rvvir"]
                if "call @tqt_run_gemm_" not in ir:
                    raise ValueError("expected a public torq-tile GEMM call")
                if (m, k, n) in SHAPES and grid[0] < 2:
                    raise ValueError("SG2044 acceptance requires multiple output tiles")

                directory.mkdir(parents=True, exist_ok=True)
                (directory / "launch.json").write_text(
                    json.dumps(dict(grid=grid, params=params))
                )
                (directory / "kernel.so").write_bytes(module.asm["so"])
                (directory / "rvv.mlir").write_text(module.asm["rvvir"])


def benchmark(args):
    if args.side != "torq":
        if args.aot is None:
            from gemm import matmul, launch_config
            from triton.backends.triton_shared.torq_tile import enable_rvv

            enable_rvv()
        else:
            import rvv_aot
    if os.getenv("TORCH_TORQ_TILE") != "1" or not torch._C._has_torq_tile:
        raise RuntimeError("requires PyTorch with torq-tile enabled")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(
        json.dumps(
            dict(
                torch_version=torch.__version__,
                inference_mode=torch.is_inference_mode_enabled(),
                threads=args.threads,
                omp={
                    k: os.getenv(k)
                    for k in (
                        "OMP_NUM_THREADS",
                        "OMP_PLACES",
                        "OMP_PROC_BIND",
                        "OMP_WAIT_POLICY",
                    )
                },
                caps=torch._C._torq_tile_capabilities(),
            )
        ),
        flush=True,
    )
    dtype = getattr(torch, args.dtype)
    for m, k, n in [args.shape] if args.shape else SHAPES:
        for layout in ("NN", "NT"):
            torch.manual_seed(19)
            a = torch.randn((m, k), dtype=dtype) * 0.25
            b = torch.randn((k, n) if layout == "NN" else (n, k), dtype=dtype) * 0.25
            if layout == "NT":
                b = b.T
            reference = (a.double() @ b.double()).to(dtype)
            events = []
            entries = {}
            if args.side != "torq":
                if args.aot is None:
                    grid, params = launch_config(
                        m,
                        k,
                        n,
                        layout == "NT",
                        threads=args.threads,
                        fp16=dtype == torch.float16,
                    )
                    (grid_x,) = grid
                    entries["triton"] = matmul
                else:
                    directory = (
                        args.aot
                        / f"t{args.threads}"
                        / f"{args.dtype}-{m}-{k}-{n}"
                        / layout
                    )
                    launch = json.loads((directory / "launch.json").read_text())
                    params = launch["params"]
                    (grid_x,) = launch["grid"]
                    if (params["M"], params["K"], params["N"], params["NT"]) != (
                        m,
                        k,
                        n,
                        layout == "NT",
                    ):
                        raise ValueError(
                            "module shape or layout disagrees with benchmark"
                        )
                    bm, bn = params["BM"], params["BN"]
                    if grid_x != ((m + bm - 1) // bm) * ((n + bn - 1) // bn):
                        raise ValueError("module grid does not cover the output tiles")
                    entries["triton"] = rvv_aot.bind(
                        str((directory / "kernel.so").resolve()),
                        m,
                        k,
                        n,
                        dtype == torch.float16,
                        layout == "NT",
                        grid_x,
                    )
                block = (params["BM"], params["BN"], params["BK"])
            if args.side != "triton":
                entries["torq"] = torch.mm
                with torch.autograd.profiler.profile(use_cpu=True) as prof:
                    torch.mm(a, b)
                events = [
                    event.key
                    for event in prof.key_averages()
                    if "torq_tile::" in event.key
                ]
                if not events:
                    raise RuntimeError("torch.mm did not dispatch to torq-tile")

            calls, counts, errors = {}, {}, {}
            for side, mm in entries.items():
                result = mm(a, b)
                torch.testing.assert_close(
                    result,
                    reference,
                    atol=0.001 if dtype == torch.float16 else 0.00005,
                    rtol=0.001,
                )
                errors[side] = (result.float() - reference.float()).abs().max().item()
                calls[side] = lambda mm=mm: mm(a, b)
                for _ in range(8):
                    calls[side]()
                counts[side] = max(
                    1,
                    min(
                        10000,
                        round(1000 * args.seconds / max(0.001, sample(calls[side], 4))),
                    ),
                )
            samples = {side: [] for side in entries}
            order = tuple(entries)
            for iteration in range(args.samples):
                for side in order if iteration % 2 == 0 else reversed(order):
                    samples[side].append(sample(calls[side], counts[side]))
            if len(samples) == 2:
                ratio = statistics.median(samples["triton"]) / statistics.median(
                    samples["torq"]
                )
                print(
                    json.dumps(
                        dict(
                            m=m,
                            k=k,
                            n=n,
                            dtype=args.dtype,
                            layout=layout,
                            threads=args.threads,
                            latency_ratio=ratio,
                            passed=ratio <= 1.05,
                        )
                    ),
                    flush=True,
                )
            for side, timings in samples.items():
                print(
                    json.dumps(
                        dict(
                            **(
                                dict(
                                    block=block,
                                    grid=grid_x,
                                    execution="jit" if args.aot is None else "aot",
                                )
                                if side == "triton"
                                else {}
                            ),
                            m=m,
                            k=k,
                            n=n,
                            dtype=args.dtype,
                            layout=layout,
                            threads=args.threads,
                            side=side,
                            ms=statistics.median(timings),
                            samples=timings,
                            reps=counts[side],
                            max_abs_error=errors[side],
                            torq_path=events if side == "torq" else [],
                        )
                    ),
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile", help="cross-compile the RVV modules")
    run = commands.add_parser(
        "run",
        help="time warm JIT calls on SG2044, including output allocation and dispatch",
    )
    for command in (compile_cmd, run):
        command.add_argument("--shape", nargs=3, type=int, metavar=("M", "K", "N"))
    compile_cmd.add_argument(
        "--dtype",
        choices=("float16", "float32"),
        nargs="+",
        default=("float32", "float16"),
    )
    compile_cmd.add_argument("modules", type=Path)
    compile_cmd.add_argument(
        "--threads",
        type=int,
        default=1,
        help="size output tiles for this board thread count",
    )
    compile_cmd.add_argument("--block", type=int, nargs=3, metavar=("BM", "BN", "BK"))
    run.add_argument(
        "--aot",
        type=Path,
        metavar="MODULES",
        help="use cross-compiled modules and the native binding",
    )
    run.add_argument("threads", type=int)
    run.add_argument("dtype", choices=("float16", "float32"))
    run.add_argument(
        "side", nargs="?", default="paired", choices=("paired", "triton", "torq")
    )
    run.add_argument("--seconds", type=float, default=0.1)
    run.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.shape and min(args.shape) < 1:
        parser.error("M, K and N must be positive")
    if args.command == "compile":
        compile_modules(args)
    else:
        if args.threads < 1 or args.seconds <= 0 or args.samples < 1:
            parser.error("threads, samples and sample duration must be positive")
        benchmark(args)


if __name__ == "__main__":
    main()
