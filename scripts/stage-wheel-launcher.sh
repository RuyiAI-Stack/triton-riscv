#!/usr/bin/env bash
# Stage the linker and runtime for serial JIT launches on runtime-only systems.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dest=$1
mkdir -p "$dest"
linker="${LLVM_SYSPATH:-$root/.cache/llvm}/bin/ld.lld"
if [[ ! -x "$linker" ]]; then linker=$(command -v ld.lld); fi
install -m 755 "$linker" "$dest/ld.lld"
math_libs=(-lm)
# Match the vector math symbols used by the existing x86 launcher.
if [[ $(uname -m) == x86_64 ]]; then math_libs+=(-lmvec); fi
"${CXX:-c++}" -O2 -std=c++17 -shared -fPIC -I"$root/backend/include" \
    "$root/backend/include/ExecutionEngine/CRunnerUtils.cpp" \
    -x c++ "$root/backend/include/ExecutionEngine/BFloatSupport.h" \
    -Wl,-soname,libtriton_riscv_runner.so -Wl,--no-as-needed "${math_libs[@]}" \
    -o "$dest/libtriton_riscv_runner.so"
strip "$dest/ld.lld" "$dest/libtriton_riscv_runner.so"
