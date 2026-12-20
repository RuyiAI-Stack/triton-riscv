# K3 packed SDPA decode

This opt-in applies to `flaggems.attention.scaled_dot_product_attention` and its
forward entry point, not the Flash APIs or the Triton IME lowering pipeline.
It requires Linux RISC-V with a SpacemiT K3 device tree, A100 cores (8–15),
contiguous CPU FP16 Q `[1,8,1,128]` and K/V `[1,8,L,128]`, `1 <= L <= 4096`,
and 8-byte-aligned Q/K. Mask, dropout, causal, GQA, explicit scale, and
gradient-requiring inputs use the existing Triton path, as do non-K3 hosts.
Eligible K3 calls fail if the helper cannot be loaded or a worker cannot run
on the A100 cores. No shared library is built or loaded by default.

The native assembly kernel packs K in eight-token tiles and runs
`smt.vfwmadot` for QK. The last tile is zero-padded when needed, with padded
scores excluded from softmax and PV. The C wrapper keeps softmax weights and
PV accumulation in FP32, returns FP16 output and FP32 base-2 log-sum-exp, and
joins the head workers before returning. No packed K is cached across calls.

## Build and smoke-test on K3

From the candidate checkout, use the SpacemiT Clang and OpenMP runtime from
the pinned environment. Build and keep artifacts outside the repository:

```bash
source "$HOME/work/k3-triton/env-main.sh"
src="$PWD/python/examples/flaggems/k3_packed_attention"
out=$(mktemp -d "$HOME/work/k3-packed-sdpa.XXXXXX")
clang="$LLVM_BINARY_DIR/clang"
omp_dir=$(dirname "$("$clang" -print-file-name=libomp.so)")
"$clang" -mcpu=spacemit-a100 -O3 -Wall -Wextra -Werror -ffp-contract=off \
    -fPIC -fopenmp -shared -Wl,-rpath,"$omp_dir" -Wl,-z,defs \
    "$src/decode.c" "$src/qk.S" -lm -o "$out/libk3_packed_attention.so"
"$LLVM_BINARY_DIR/llvm-objdump" -d --mcpu=spacemit-a100 \
    "$out/libk3_packed_attention.so" > "$out/k3_packed_attention.dis"

export TRITON_RISCV_K3_PACKED_ATTENTION=1
export TRITON_RISCV_K3_PACKED_ATTENTION_LIB="$out/libk3_packed_attention.so"
export TRITON_CACHE_DIR="$out/triton-cache" TRITON_RISCV_CROSS_COMPILE=1
export TRITON_RISCV_OPENMP_THREADS=8 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
unset TRITON_RISCV_USE_IME
"$HOME/work/k3-triton/k3_ai/aix" "$VIRTUAL_ENV/bin/python" -B -m pytest \
    -p no:cacheprovider --basetemp="$out/pytest" \
    python/examples/flaggems/test_k3_packed_attention.py
```
