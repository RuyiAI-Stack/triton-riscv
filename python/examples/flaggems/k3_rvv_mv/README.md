# K3 native FP16 RVV mv

The public `mv` uses pure Triton by default. To opt in, build
`libk3_rvv_mv.so` explicitly, set `TRITON_RISCV_K3_MV=1`, and set
`TRITON_RISCV_K3_MV_LIB` to the absolute path of the built library.

The native path targets Linux riscv64 on SpacemiT K3 A100. The matrix
`[rows, cols]` and vector `[cols]` must be contiguous, strided CPU FP16
tensors with naturally aligned (2-byte) data pointers. Neither input may
require gradients or be a lazy negative view. `rows` must be at least 128
and divisible by 16, `cols` at least 128 and divisible by 128, and
`rows * cols` must be less than `2^31`.

Disabled calls, ineligible inputs, and non-K3 hosts use Triton. Once the
native path is selected, invalid affinity, a missing or invalid library,
or a nonzero native status raises an error instead of falling back. The
helper checks that all eight OpenMP workers are confined to A100 CPUs 8–15
and have `VLEN=1024` before writing output.

The RVV kernel processes four rows at a time with one 128-lane FP32
accumulator per row. It reduces each accumulator in lane order and narrows
the result once to FP16.

## Build and verify on K3

Run in Bash from the repository root. The library and test artifacts go in
a fresh directory under `/tmp`.

```bash
set -eo pipefail
source "$HOME/work/k3-triton/env-main.sh"
set -u
src="$PWD/python/examples/flaggems/k3_rvv_mv"
out=$(mktemp -d /tmp/k3-rvv-mv.XXXXXX)
clang="$LLVM_BINARY_DIR/clang"
omp=$("$clang" -print-file-name=libomp.so)
test -f "$omp"
"$clang" -target riscv64-linux-gnu -mcpu=spacemit-a100 \
    -O3 -ffp-contract=off -fopenmp -shared -fPIC \
    -Wall -Wextra -Werror -Wl,-rpath,"$(dirname "$omp")" -Wl,-z,defs \
    "$src/mv.c" "$src/rows.S" -o "$out/libk3_rvv_mv.so"
```

From the same Bash shell, launch both test files through `aix` to select the
A100 CPUs:

```bash
export TRITON_RISCV_K3_MV=1
export TRITON_RISCV_K3_MV_LIB="$out/libk3_rvv_mv.so"
export TRITON_CACHE_DIR="$out/triton-cache" TRITON_RISCV_CROSS_COMPILE=1
export TRITON_RISCV_OPENMP_THREADS=8 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=8
export OPENBLAS_NUM_THREADS=1
unset TRITON_RISCV_USE_IME
"$HOME/work/k3-triton/k3_ai/aix" "$VIRTUAL_ENV/bin/python" -B -m pytest \
    -p no:cacheprovider --basetemp="$out/pytest" \
    python/examples/flaggems/test_mv.py \
    python/examples/flaggems/test_k3_rvv_mv.py
```
