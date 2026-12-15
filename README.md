# triton-riscv

Triton compiler for RISC-V platforms.

This repository is forked from [triton-shared](https://github.com/microsoft/triton-shared) and provides a Triton compiler backend for RISC-V. The upstream triton-shared repo is no longer maintained, so this project is developed independently under the name triton-riscv.

Triton acts as a frontend (Python AST → TTIR); triton-riscv handles the rest of the pipeline (TTIR → Linalg → LLVM IR → native object). No NVIDIA or AMD toolchain is required.

**Compilation pipeline:**

```
Python @triton.jit
  └─► TTIR  (triton: ast_to_ttir + make_ttir passes)
        └─► Linalg MLIR  (triton-shared-opt --triton-to-linalg-experimental)
              └─► LLVM MLIR  (Buddy Compiler lowering passes)
                    └─► LLVM IR  (mlir-translate --mlir-to-llvmir)
                          └─► native .o  (llc -filetype=obj)
```

## Install

### From binary

```sh
python3 -m venv .venv && . .venv/bin/activate

# Get the wheel from https://github.com/RuyiAI-Stack/triton-riscv/releases
pip install /path/to/triton-*.whl
```

### From source

1. Clone the repository and create a virtualenv.

```sh
git clone https://github.com/RuyiAI-Stack/triton-riscv.git
cd triton-riscv
python3 -m venv .venv && . .venv/bin/activate
```

2. [Optional] Build buddy-mlir and LLVM from source.

`make setup` reuses anything already unpacked under `.cache/`, so a local build is picked up with
no extra configuration. Skip this step to have the script download the prebuilt releases instead.

```sh
# LLVM: the fork from RuyiAI-Stack/llvm-project.
cmake -G Ninja -S llvm-project/llvm -B llvm-build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$PWD/.cache/llvm \
    -DLLVM_ENABLE_PROJECTS="mlir;lld;clang" \
    -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU;RISCV" \
    -DLLVM_ENABLE_DUMP=ON \
    -DLLVM_INSTALL_UTILS=ON \
    -DLLVM_INCLUDE_TESTS=ON
cmake --build llvm-build --target install -j

# buddy-mlir
cmake -G Ninja -S buddy-mlir -B buddy-build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$PWD/.cache/buddy \
    -DLLVM_DIR=$PWD/.cache/llvm/lib/cmake/llvm \
    -DMLIR_DIR=$PWD/.cache/llvm/lib/cmake/mlir \
    -DLLVM_MAIN_SRC_DIR=$PWD/llvm-project/llvm \
    -DBUDDY_MLIR_ENABLE_PYTHON_PACKAGES=OFF
cmake --build buddy-build --target install -j
```

3. Build and test.

```sh
make setup    # installs the build deps, clones Triton, applies patches/, fetches what step 2 skipped
make build    # builds Triton and installs the backend
make test     # the plugin's lit tests and the example suite
```

### Test the installation

`scripts/env.sh` exports what the backend and the lit tests need to find the toolchains and the
staged `triton-shared-opt`, so source it before running anything by hand.

```sh
source scripts/env.sh
python3 -c "import triton; print(triton.__version__, triton.runtime.driver.active.get_current_target())"
```

On RISC-V it prints `3.9.0 GPUTarget(backend='cpu', arch=0, warp_size=0)`; on RISC-V with an AMD GPU
it prints `3.9.0 GPUTarget(backend='hip', arch='gfx942', warp_size=64)`, with the GPU's own arch.

## Quick start

### RISC-V CPU

```py
# gemm.py
import torch
import triton
import triton.language as tl


@triton.jit
def matmul(a_ptr, b_ptr, c_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offs[:, None] * BLOCK + offs[None, :])
    b = tl.load(b_ptr + offs[:, None] * BLOCK + offs[None, :])
    tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], tl.dot(a, b))


device = triton.runtime.driver.active.get_active_torch_device()
assert device.type == "cpu"
BLOCK = 16
a = torch.randn(BLOCK, BLOCK, device=device)
b = torch.randn(BLOCK, BLOCK, device=device)
c = torch.empty(BLOCK, BLOCK, device=device)
matmul[(1,)](a, b, c, BLOCK=BLOCK)
target = triton.runtime.driver.active.get_current_target()
print(f"ok: {torch.allclose(c, a @ b, rtol=1e-3, atol=1e-3)} | {device.type} / {target.backend}")
```

```sh
python gemm.py          # ok: True
```

#### Trace FP16 matmul on a native CPU

From a checkout with the CPU backend and FP16 support, run:

```sh
python python/performance/profile_matmul.py --trace matmul.json
```

Open the JSON file in [Perfetto](https://ui.perfetto.dev/). Each of the
eight numbered calls shows its M×N×K shape. Zoom in on a call to see the
nested CPU launch. The outer interval includes Python and any JIT work;
the inner interval spans Triton's synchronous launch hooks, including
pointer checks. Neither is a steady-state benchmark.

The script compares every output to a float32 PyTorch reference rounded
to FP16. With `--trace` it also requires one CPU launch per call before
writing a new file. For example, setting `TRITON_RISCV_MATMUL_BLOCK_M=256`
makes the first shape fall back to PyTorch: the output alone would not
identify that fallback. Omit `--trace` to check the same inputs under
an external profiler without installing hooks.

#### RVV

The vector extension is on by default -- `+v` is in the backend's `llc` feature string
(`+m,+a,+f,+d,+c,+v,+zfh,+zvfh,+zba,+zbb,+zvfbfmin`; `TRITON_RISCV_LLC_FEATURES` overrides it) -- so
the GEMM above already comes out vectorized. To see it, ask for the RISC-V target explicitly
and count the instructions in the object:

```py
compiled = matmul.warmup(
    a, b, c, BLOCK=BLOCK, grid=(1,),
    target_triple="riscv64-unknown-linux-gnu",   # the backend targets the host by default
)
open("gemm.o", "wb").write(compiled.asm["obj"])
```

```sh
llvm-objdump -d gemm.o | grep -oE "vsetivli|vle32\.v|vse32\.v|vfmacc\.vf|vfadd\.vf" | sort | uniq -c
```

```
      1 vfadd.vf
      9 vfmacc.vf
     12 vle32.v
     11 vse32.v
      2 vsetivli
```

#### SpacemiT IME

SpacemiT's integrated matrix extension (IME) adds `vmadot` for integers and `vfmadot` for
fp16, and the backend can lower `tl.dot` straight to them. Set `TRITON_RISCV_USE_IME=1` and
`linalg.matmul` goes through buddy-mlir's IME dialect (`--lower-linalg-to-ime`,
`--lower-ime`) with the object built for `+xsmtime`.

```py
# ime.py
import os
import torch
import triton
import triton.language as tl

os.environ["TRITON_RISCV_USE_IME"] = "1"


@triton.jit
def matmul_i8(a_ptr, b_ptr, c_ptr):
    m = tl.arange(0, 4)
    n = tl.arange(0, 4)
    k = tl.arange(0, 8)
    a = tl.load(a_ptr + m[:, None] * 8 + k[None, :])
    b = tl.load(b_ptr + k[:, None] * 4 + n[None, :])
    tl.store(c_ptr + m[:, None] * 4 + n[None, :], tl.dot(a, b, out_dtype=tl.int32))


a = torch.randint(-8, 8, (4, 8), dtype=torch.int8)
b = torch.randint(-8, 8, (8, 4), dtype=torch.int8)
c = torch.empty((4, 4), dtype=torch.int32)
open("ime.o", "wb").write(matmul_i8.warmup(a, b, c, grid=(1,)).asm["obj"])
```

```sh
llvm-objdump -d ime.o | grep -E "vmadot|vle8|vsetvli"
```

```
  80: vsetvli  zero, a1, e8, m4, ta, ma
  88: vle8.v   v8, (s1)
 13c: vsetvli  zero, a7, e8, m4, ta, ma
 140: vle8.v   v8, (s6)
 144: vle8.v   v12, (a2)
 148: vsetvli  zero, a7, e32, m4, ta, ma
 150: vmadot   v16, v8, v12
 26a: vsetvli  zero, a0, e8, m4, ta, ma
 26e: vle8.v   v8, (t0)
```

### AMD GPU

```py
# gemm.py
import torch
import triton
import triton.language as tl


@triton.jit
def matmul(a_ptr, b_ptr, c_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offs[:, None] * BLOCK + offs[None, :])
    b = tl.load(b_ptr + offs[:, None] * BLOCK + offs[None, :])
    tl.store(c_ptr + offs[:, None] * BLOCK + offs[None, :], tl.dot(a, b))


device = triton.runtime.driver.active.get_active_torch_device()
assert device.type == "cuda"   # ROCm hands out a cuda device, like CUDA does
BLOCK = 16
a = torch.randn(BLOCK, BLOCK, device=device)
b = torch.randn(BLOCK, BLOCK, device=device)
c = torch.empty(BLOCK, BLOCK, device=device)
matmul[(1,)](a, b, c, BLOCK=BLOCK)
target = triton.runtime.driver.active.get_current_target()
print(f"ok: {torch.allclose(c, a @ b, rtol=1e-3, atol=1e-3)} | {device.type} / {target.backend}")
```

On a machine with ROCm the AMD backend activates on its own (`is_active()` asks torch for
`torch.version.hip`), so nothing else changes: these are ordinary Triton kernels, and
upstream's tutorials are written the same way.

Install torch and ROCm before running: the AMD backend activates through torch, so make
sure the torch you install has AMD support.

```sh
pip install torch   # a build that can use AMD GPUs
```

To force the CPU backend, set `TRITON_DEFAULT_BACKEND=triton_shared`.

The wheel does not ship the ROCm runtime: it needs a working ROCm installation and an AMD
GPU.

## Generate and run RVV ELF files with QEMU

The backend can compile a Python Triton kernel directly to a self-contained RISC-V Linux ELF, automatically generate its runner, execute it with QEMU, and verify outputs. No user-written C runner is required.

```sh
source scripts/env.sh
python python/examples/rvv_vec_add_elf.py
```

See [docs/06-RISCV-QEMU.md](docs/06-RISCV-QEMU.md) for toolchain setup, the end-to-end API, output verification, and troubleshooting.

See [docs/07-Optimization.md](docs/07-Optimization.md) for the current code-generation bottlenecks, correctness gaps, and optimization priorities identified from the RVV and bufferization analysis.

## FAQ

Building on RISC-V often runs into dependency issues; we're happy to help if you run into trouble.

### Fortran library mismatch when building PyTorch

Preload the correct Fortran library by adding the following to your virtualenv’s `activate` script (e.g. `~/triton/.venv/bin/activate`):

```sh
export LD_PRELOAD=/usr/lib64/libgfortran.so.5:$LD_PRELOAD
```

## BOSCAME AOT Contract export

The optional `boscame` target exports verified standard buffer MLIR and a
manifest without a device driver or Buddy build dependency. See
[the AOT API](docs/BoscameAOT.md) and the FPGA example index
[examples/BOSCAMEFPGA/README.md](examples/BOSCAMEFPGA/README.md).
CPUBackend remains the only concrete backend plugin; CPU/RISC-V/IME defaults
are unchanged.

The first line of `buddy-hash.txt` pins the Buddy source commit for BOSCAME /
FPGA workflows. Build its LLVM/MLIR and Buddy tools from that checkout when you
need the BOSCAME backend. The second line names the upstream prebuilt toolchain
release used by `make setup` / CPU CI; those packages do not contain this
branch's BOSCAME backend. AOT Contract export itself needs only LLVM/MLIR and
Triton.
