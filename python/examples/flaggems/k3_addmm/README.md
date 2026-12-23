# K3 native FP16 addmm

`addmm`, `addmm_out`, `addmm_dtype`, and `addmm_dtype_out` use Triton by
default. To opt in, build `libk3_addmm.so` explicitly, set
`TRITON_RISCV_K3_ADDMM=1`, and set `TRITON_RISCV_K3_ADDMM_LIB` to its absolute
path. The dispatcher loads the helper only for a call selected for native IME.

The Python guard selects native IME only on Linux riscv64 on SpacemiT K3,
with `alpha = beta = 1`. `A[M,K]`, `B[K,N]`, `bias[N]`, and `out[M,N]`
must be contiguous, strided CPU FP16 tensors with 8-byte-aligned data pointers.
None may require gradients or be lazy negative views. The output must not
overlap any input or itself. `M`, `N`, and `K` must be positive signed 32-bit
dimensions, each at least 256, and divisible by 16, 32, and 8, respectively.
This shape range is a dispatch heuristic, not a performance guarantee.
The dtype variants use the same guard before any bias cast; valid calls
requesting FP32 output use Triton.

The helper packs both matrices on every call, accumulates the dot product in
FP32, and adds the broadcast bias in FP32 before narrowing once to FP16.
Launch Python through `aix`: the caller's affinity must be confined to A100
CPUs 8–15, and the helper checks that all eight OpenMP workers are confined to
those CPUs and have `VLEN=1024` before packing or writing output.

Disabled calls, ineligible arguments, and non-K3 hosts use Triton. For a
selected call, invalid affinity, a missing or invalid library, or a nonzero
native status raises an error instead of retrying with Triton. The helper
does not provide a native RVV fallback.

## Build and verify on K3

Run the native build in Bash from the repository root. The library and test
artifacts go in a fresh directory outside the checkout.

```bash
set -eo pipefail
source "$HOME/work/k3-triton/env-main.sh"
set -u
src="$PWD/python/examples/flaggems/k3_addmm"
out=$(mktemp -d /tmp/k3-addmm.XXXXXX)
clang="$LLVM_BINARY_DIR/clang"
omp=$("$clang" -print-file-name=libomp.so)
test -f "$omp"
"$clang" -target riscv64-linux-gnu -mcpu=spacemit-a100 \
    -O3 -ffp-contract=off -fopenmp -shared -fPIC \
    -Wall -Wextra -Werror -Wl,-rpath,"$(dirname "$omp")" -Wl,-z,defs \
    "$src/ime.c" "$src/ime.S" -o "$out/libk3_addmm.so"
```

After building, run both test suites from the same Bash shell:

```bash
export TRITON_RISCV_K3_ADDMM=1
export TRITON_RISCV_K3_ADDMM_LIB="$out/libk3_addmm.so"
export TRITON_CACHE_DIR="$out/triton-cache" TRITON_RISCV_CROSS_COMPILE=1
export TRITON_RISCV_OPENMP_THREADS=8 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=8
export OPENBLAS_NUM_THREADS=1
unset TRITON_RISCV_USE_IME
"$HOME/work/k3-triton/k3_ai/aix" "$VIRTUAL_ENV/bin/python" -B -m pytest \
    -p no:cacheprovider --basetemp="$out/pytest" \
    python/examples/flaggems/test_addmm.py \
    python/examples/flaggems/test_k3_addmm.py
```
