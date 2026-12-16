"""Check eight FP16 CPU matmuls and optionally trace the CPU launcher."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch
from triton import knobs

from test_performance_matmul import matmul


# M, N, K. Keep call numbers stable across traces and external profilers.
SHAPES = (
    (128, 128, 256),
    (256, 256, 2048),
    (384, 256, 2048),
    (512, 256, 2048),
    (512, 128, 2048),
    (512, 256, 1024),
    (256, 128, 512),
    (128, 64, 128),
)


def trace_call(a, b, index, events):
    """Distinguish the Python call (including JIT) from the CPU launch."""
    launches = []
    exits = []

    def enter(metadata):
        launches.append((perf_counter_ns(), metadata))

    def leave(metadata):
        exits.append(perf_counter_ns())

    knobs.runtime.launch_enter_hook.add(enter)
    knobs.runtime.launch_exit_hook.add(leave)
    try:
        start = perf_counter_ns()
        output = matmul(a, b)
        end = perf_counter_ns()
    finally:
        knobs.runtime.launch_exit_hook.remove(leave)
        knobs.runtime.launch_enter_hook.remove(enter)

    m, k = a.shape
    n = b.shape[1]
    label = f"matmul {index:03d} ({m}x{n}x{k})"
    if len(launches) != 1 or len(exits) != 1:
        raise RuntimeError(
            f"{label}: expected one Triton CPU launch, got "
            f"{len(launches)} entries and {len(exits)} exits. "
            "Check block sizes: unaligned shapes use torch.matmul."
        )
    entered, metadata = launches[0]
    for name, begin, finish in (
        (label, start, end),
        (metadata.get()["name"], entered, exits[0]),
    ):
        events.append(
            {
                "ph": "X",
                "name": name,
                "pid": 1,
                "tid": 1,
                "ts": begin / 1000,
                "dur": (finish - begin) / 1000,
                "args": {"call": index, "M": m, "N": n, "K": k},
            }
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1215)
    parser.add_argument("--trace", type=Path, help="New Perfetto JSON file")
    args = parser.parse_args()
    if args.trace and args.trace.exists():
        parser.error(f"{args.trace} already exists; choose a new file")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    events = []
    for index, (m, n, k) in enumerate(SHAPES, 1):
        # Small multiples of 1/8 keep FP32 partial sums exact for K <= 2048.
        a = torch.randint(-15, 16, (m, k)).half() / 8
        b = torch.randint(-15, 16, (k, n)).half() / 8
        expected = (a.float() @ b.float()).half()
        if args.trace:
            output = trace_call(a, b, index, events)
        else:
            output = matmul(a, b)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        print(f"{index:03d} M={m} N={n} K={k}: checked {output.numel()} values")

    if args.trace:
        with args.trace.open("x", encoding="utf-8") as stream:
            json.dump({"traceEvents": events}, stream)
        print(f"Open {args.trace} in Perfetto")


if __name__ == "__main__":
    main()
