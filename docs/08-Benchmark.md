# Benchmarking Triton-RISCV

This document explains how to run the Python performance benchmarks under
`python/performance/`. These benchmarks compare Triton-RISCV CPU backend
results against PyTorch for both correctness and execution time. When the
Buddy Python frontend is available, they also add a `torch+buddy-mlir` column
that measures the PyTorch reference function through `torch.compile` with the
Buddy MLIR backend.

## 1. Environment Setup

Activate the same Python environment used to build and run Triton-RISCV, then
source the repository environment helper:

```sh
source /path/to/your/venv/bin/activate
cd /path/to/triton-riscv
source scripts/env.sh
```

The helper sets paths for the Triton plugin, Buddy/LLVM tools, and Triton's
runtime cache directories. If you changed backend Python code, lowering passes,
or C++ sources, rebuild and clear stale kernel cache entries before measuring:

```sh
make build
rm -rf ~/.triton/cache
```

The Buddy column needs Buddy's Python packages. The benchmark helper first uses
`BUDDY_MLIR_PYTHON_PACKAGES_DIR` when set, then tries
`$BUDDY_DIR/build/python_packages` when that is set, and finally the common sibling checkout
path `../buddy-mlir/build/python_packages`.

## 2. Run All Benchmarks

### Public operator comparisons

Cross-stack operator comparisons must use each stack's primary public operator
entry. The standalone kernels under `python/performance/` are implementation
experiments; they must not substitute for an uncovered public operator. For
Softmax, use `flaggems.softmax.softmax` from `python/examples` as the Triton-RISCV
entry, and record the reduction dimension, shape, dtype, strides and correctness
tolerance. The scalar-loop `test_performance_softmax.softmax` entry is a separate
diagnostic and does not represent public Softmax performance. Apply the same
policy to the standalone sum and matmul experiments. If the primary entry cannot
execute a case correctly, report a coverage gap rather than timing an alternative.

Keep diagnostic results separate from the formal comparison table and any
win/loss or aggregate statistic. Use a new output path and cache directory for
each experiment so previous measurements remain available.

Use the aggregate runner to execute every `test_performance_*.py` file:

```sh
python python/performance/run_all.py
```

The runner discovers all benchmark scripts, adds `python/performance/` to
`PYTHONPATH`, and runs each case in a separate Python process. If any benchmark
fails, it prints a failure summary and exits with a nonzero status. It also
writes a CSV file by default:

```text
artifacts/performance/triton_riscv_bench.csv
```

To run a subset, pass filename stems:

```sh
python python/performance/run_all.py matmul vec_add softmax
```

To choose a CSV path:

```sh
python python/performance/run_all.py matmul --csv artifacts/performance/matmul.csv
```

By default PyTorch uses its normal CPU thread settings, which may use many CPU
threads through ATen, OpenMP, MKL, or oneDNN depending on the local build. To run
a single-threaded PyTorch CPU baseline:

```sh
python python/performance/run_all.py matmul --torch-threads 1
```

These names map to:

```text
matmul  -> python/performance/test_performance_matmul.py
vec_add -> python/performance/test_performance_vec_add.py
softmax -> python/performance/test_performance_softmax.py
```

## 3. Run a Single Benchmark Script

You can also run a benchmark file directly. Because `benchmark.py` is a local
module in `python/performance/`, set `PYTHONPATH` when running a script by path:

```sh
PYTHONPATH="$PWD/python/performance:$PYTHONPATH" \
python python/performance/test_performance_matmul.py
```

Do not install the unrelated PyPI package named `benchmark`. The benchmarks in
this repository import the local file:

```text
python/performance/benchmark.py
```

`scripts/env.sh` sets `PYTHONSAFEPATH=1`, so relying on Python's
implicit script-directory import behavior is not portable. Use `run_all.py` or
set `PYTHONPATH` explicitly.

## 4. Output Format

Each benchmark case first checks Triton-RISCV output against a PyTorch reference
and then measures both providers.
The fields mean:

- `torch(baseline)`: Average PyTorch wall time.
- `torch+buddy`: Average wall time for the PyTorch reference compiled with
  Buddy MLIR through `torch.compile`.
- `status`: Provider-specific correctness or availability. `PASS` means the
  provider output matched the PyTorch reference, `SKIP` means the Buddy provider
  was not available or was disabled, and `FAIL` means compilation, execution, or
  correctness failed for that provider.
- `speedup`: `torch / provider`. Values below `1.0x` mean that provider was
  slower than PyTorch for that case.
- `triton-riscv`: Average Triton-RISCV wall time.

The CSV stores raw second values for the table columns, plus `buddy_status`,
`buddy_speedup`, `buddy_error`, `warmup`, and `repeats`. It also retains
process CPU timing columns for detailed analysis. The default timing policy is
still 5 warmup executions and 20 measured repeats per provider. Disable the
Buddy column with:

```sh
TRITON_RISCV_BENCH_BUDDY=0 python python/performance/run_all.py matmul
```

The benchmark helper also checks that all tensor outputs are CPU tensors. If a
PyTorch reference or Triton-RISCV provider returns a CUDA tensor, the benchmark
fails instead of reporting a timing row.

## 5. What Is Being Measured

The `python/performance/` benchmarks run the Triton-RISCV CPU backend in the
current Python process and compare it with PyTorch CPU operations. They are
useful for:

- catching correctness regressions against PyTorch references;
- comparing host-side execution time for supported lowering patterns;
- measuring changes in allocation, copy, and CPU-backend overhead;
- quickly checking whether a pass or backend change affects existing kernels.

They are not final RISC-V hardware performance numbers. QEMU is useful for
correctness and RVV code-generation checks, but host-side Python benchmark
results do not predict exact RVV speedups. Final performance conclusions require
measurement on target RISC-V hardware.

Large gaps against PyTorch are expected at this stage. PyTorch CPU kernels are
heavily optimized and may use vendor math libraries and many host CPU threads.
Triton-RISCV's CPU backend currently measures the repository's lowering/runtime
path rather than a tuned CPU math library implementation.

For ELF/QEMU execution, use the workflow in
[`docs/06-RISCV-QEMU.md`](06-RISCV-QEMU.md).

## 6. Benchmark Coverage

All files matching `python/performance/test_performance_*.py` use the common
comparison helper:

```python
benchmark.compare_providers(
    "bench_name(...)",
    {
        "torch": lambda: torch_reference(...),
        "triton-riscv": lambda: triton_riscv_implementation(...),
    },
)
```

`compare_providers` automatically adds `torch+buddy-mlir` from the `torch`
provider when Buddy is enabled, so benchmark files do not need a third callable
for the common case.

The helper checks correctness once before timing. Floating-point cases can pass
case-specific tolerances through `rtol` and `atol`.

When adding a new benchmark:

1. Write the Triton-RISCV implementation as a callable returning its output.
2. Write an equivalent PyTorch reference returning the same output structure.
3. Use `benchmark.compare_providers`.
4. Keep inputs fixed across providers so correctness and timing are comparable.
5. Clone tensors for providers that mutate inputs in place.

## 7. Troubleshooting

### `ModuleNotFoundError: No module named 'benchmark'`

Use the aggregate runner:

```sh
python python/performance/run_all.py matmul
```

Or set `PYTHONPATH` for direct script execution:

```sh
PYTHONPATH="$PWD/python/performance:$PYTHONPATH" \
python python/performance/test_performance_matmul.py
```

### `Unable to locate 'buddy-opt'`

Source the environment helper before running benchmarks:

```sh
source scripts/env.sh
```

If your Buddy build is not in the default location, set `BUDDY_DIR` before running the
benchmarks.

### Stale Backend Changes Are Not Reflected

Rebuild the backend and remove cached kernels:

```sh
make build
rm -rf ~/.triton/cache
```

### A Benchmark Is Very Slow

`run_all.py` uses each script's default sizes, and some cases intentionally use
large tensors. Run a subset while iterating:

```sh
python python/performance/run_all.py vec_add matmul
```

For local debugging, temporarily reduce the sizes in the target benchmark file
or call its `bench_*` function from a short Python snippet with smaller inputs.
