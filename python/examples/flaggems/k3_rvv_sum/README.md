# K3 native RVV sum

The native path is disabled by default. There is no implicit build or loading:
build the helper explicitly, set `TRITON_RISCV_K3_RVV_SUM=1`, and point
`TRITON_RISCV_K3_RVV_SUM_LIB` at the built `libk3_rvv_sum.so`.

The helper runs on Linux riscv64 SpacemiT K3 A100 CPUs 8-15 (`VLEN=1024`)
with exactly eight workers. It handles full `sum` and `sum_out` reductions of
contiguous CPU FP32 tensors with strided layout and `numel >= 65536`, including
tails. The dtype must be omitted or explicitly FP32, and the output is a scalar
FP32 tensor. Input and output must be naturally aligned and cannot require
gradients or be negative views.

Disabled calls, unsupported tensors, and non-K3 hosts use Triton. With the
opt-in enabled, eligible K3 calls fail on incorrect CPU affinity or a missing
or invalid helper. The native reduction uses four independent accumulators and
no IME. Its summation order differs from Triton's, so results can differ in
rounding.

## Build and verify on K3

Run this in Bash from the checkout root. The helper and test artifacts go
outside the checkout. Launch Python through `aix` to select the A100 CPUs.

```bash
source "$HOME/work/k3-triton/env-main.sh"
src="$PWD/python/examples/flaggems/k3_rvv_sum"
out=$(mktemp -d "$HOME/work/k3-rvv-sum.XXXXXX")
clang="$LLVM_BINARY_DIR/clang"
omp_dir=$(dirname "$("$clang" -print-file-name=libomp.so)")
"$clang" -mcpu=spacemit-a100 -O3 -ffp-contract=off -fopenmp -shared -fPIC \
    -Wall -Wextra -Werror -Wl,-rpath,"$omp_dir" -Wl,-z,defs \
    "$src/sum.c" "$src/reduce.S" -o "$out/libk3_rvv_sum.so"

export TRITON_RISCV_K3_RVV_SUM=1
export TRITON_RISCV_K3_RVV_SUM_LIB="$out/libk3_rvv_sum.so"
export TRITON_CACHE_DIR="$out/triton-cache" TRITON_RISCV_CROSS_COMPILE=1
export TRITON_RISCV_OPENMP_THREADS=8 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
unset TRITON_RISCV_USE_IME
"$HOME/work/k3-triton/k3_ai/aix" "$VIRTUAL_ENV/bin/python" -B -m pytest \
    -p no:cacheprovider --basetemp="$out/pytest" \
    python/examples/flaggems/test_sum.py \
    python/examples/flaggems/test_k3_rvv_sum.py
```
