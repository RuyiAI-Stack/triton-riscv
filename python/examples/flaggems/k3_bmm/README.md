# K3 native FP16 BMM

`bmm(A, B)` and `bmm_out(A, B, out)` use Triton by default. There is no
implicit build or loading. To opt in, build `libk3_bmm.so`, set
`TRITON_RISCV_K3_BMM=1`, and set `TRITON_RISCV_K3_BMM_LIB` to its path.

The native helper requires Linux riscv64 on SpacemiT K3. Launch Python through
`aix` to run with eight A100 workers on CPUs 8 to 15 (`VLEN=1024`). Inputs
`A` and `B` have shapes `(batch, M, K)` and `(batch, K, N)`; the result has
shape `(batch, M, N)`. All four dimensions must be positive and fit in signed
`int32`. Both inputs and the output must be contiguous CPU FP16 tensors with
strided layout. None may require gradients or be negative views. The output
must not overlap either input or itself.

- **IME:** `M`, `N`, and `K` must each be at least 256 and be multiples of
  16, 32, and 8, respectively. All three data pointers must be 8-byte aligned.
  If this shape selects IME but a pointer is misaligned, the call uses Triton,
  not RVV. IME packs its inputs on every call.
- **RVV:** Other eligible shapes use RVV if all three pointers are naturally
  aligned for FP16. Otherwise the call uses Triton.

Both native kernels accumulate in FP32. The IME shape rule is a dispatch
heuristic, not a universal performance threshold.

Disabled calls, ineligible tensors, and non-K3 hosts use Triton. With the
opt-in enabled, a call selected for native execution fails on incorrect CPU
affinity, a missing or invalid helper, or a native kernel error rather than
retrying with Triton.

## Build and verify on K3

Run this in Bash from the repository root. The helper and test artifacts go
outside the checkout.

```bash
source "$HOME/work/k3-triton/env-main.sh"
src="$PWD/python/examples/flaggems/k3_bmm"
out=$(mktemp -d "$HOME/work/k3-bmm.XXXXXX")
clang="$LLVM_BINARY_DIR/clang"
omp_dir=$(dirname "$("$clang" -print-file-name=libomp.so)")
"$clang" -mcpu=spacemit-a100 -O3 -ffp-contract=off -fopenmp -shared -fPIC \
    -Wall -Wextra -Werror -Wl,-rpath,"$omp_dir" -Wl,-z,defs \
    "$src/ime.c" "$src/ime.S" "$src/rvv.c" -o "$out/libk3_bmm.so"

export TRITON_RISCV_K3_BMM=1
export TRITON_RISCV_K3_BMM_LIB="$out/libk3_bmm.so"
export TRITON_CACHE_DIR="$out/triton-cache" TRITON_RISCV_CROSS_COMPILE=1
export TRITON_RISCV_OPENMP_THREADS=8 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=8
export OPENBLAS_NUM_THREADS=1
unset TRITON_RISCV_USE_IME
"$HOME/work/k3-triton/k3_ai/aix" "$VIRTUAL_ENV/bin/python" -B -m pytest \
    -p no:cacheprovider --basetemp="$out/pytest" \
    python/examples/flaggems/test_bmm.py \
    python/examples/flaggems/test_k3_bmm.py
```
