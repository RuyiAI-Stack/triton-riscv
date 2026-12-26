"""
Triton-riscv backend compiler: shared conversions, optional BOSCAME AOT contract
export, then buddy-opt / LLVM for RISC-V.

Inputs: Triton TTIR modules and backend options (including AOT-only / contract
flags).

Outputs: object, assembly, or verified contract artifacts. No live device is
required in AOT-only mode.

When used: triton.compile and the FPGA export path once the shared plugin is
installed.
"""

import functools
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any, Tuple

import triton
from triton._C.libtriton import ir, passes
from triton.backends.compiler import BaseBackend, GPUTarget

from .contract import AOT_ONLY, BoscameDelegate
from .contract import ContractArtifact as ContractArtifact
from .contract import export_contract as export_contract
from .paths import (
    _get_buddy_bin_path,
    _get_buddy_opt_path,
    _get_llvm_bin_path,
    _get_triton_shared_opt_path,
)
from .riscv import DEFAULT_LLC_FEATURES, RiscvToolchain


def _get_buddy_translate_path() -> str:
    """Path to buddy-translate (bundled in the `buddy` package or a build tree)."""
    return _get_buddy_bin_path("buddy-translate")


def _get_buddy_llc_path() -> str:
    """Path to buddy-llc (bundled in the `buddy` package or a build tree)."""
    return _get_buddy_bin_path("buddy-llc")


def _use_ime_pipeline() -> bool:
    """Return True when the IME (RISC-V matrix-extension) lowering path should be used.

    Set the environment variable TRITON_RISCV_USE_IME=1 to activate.  The IME
    pipeline lowers linalg.matmul to ime.vfmadot (fp16) / ime.vmadot (int)
    instructions via buddy-mlir and cross-compiles to a RISC-V ELF object.
    """
    return os.getenv("TRITON_RISCV_USE_IME", "") == "1"


def _get_openmp_num_threads() -> int:
    value = os.getenv("TRITON_RISCV_OPENMP_THREADS", "0")
    if value == "":
        return 0
    try:
        threads = int(value)
    except ValueError as exc:
        raise ValueError(
            "TRITON_RISCV_OPENMP_THREADS must be an integer thread count"
        ) from exc
    if threads < 0:
        raise ValueError("TRITON_RISCV_OPENMP_THREADS must be non-negative")
    return threads


def _dump_ir_if_needed(files):
    path = os.getenv("TRITON_SHARED_DUMP_PATH", "")
    if not path:
        return
    os.makedirs(path, exist_ok=True)
    for f in files:
        if os.path.isfile(f):
            shutil.copy(f, os.path.join(path, os.path.basename(f)))


def _get_sanitizer_type():
    # returns "" if not set
    # throws error if set to something other than "asan" or "tsan"
    sanitizer_type = os.getenv("TRITON_SHARED_SANITIZER_TYPE", "")

    if sanitizer_type != "" and sanitizer_type != "asan" and sanitizer_type != "tsan":
        # throw error
        raise Exception(f"TRITON_SHARED_SANITIZER_TYPE {sanitizer_type} is invalid.")

    return sanitizer_type


def _ttir_to_ttsharedir(mod, options=None):
    # Get Triton-MLIR as string
    ttir_code = str(mod)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "tt.mlir")
        dst_path = os.path.join(tmpdir, "ttshared.mlir")
        Path(src_path).write_text(ttir_code)
        _dump_ir_if_needed([src_path])
        triton_shared_opt_path = _get_triton_shared_opt_path()

        linalg_experimental_opts = "structured-ldst-mode=tensor-first-vector-cpu"
        target = getattr(options, "target_triple", None) or platform.machine()
        if (
            getattr(options, "allow_fp_reassoc", False)
            and target.split("-", 1)[0] in {"x86_64", "AMD64", "riscv64"}
            and not _use_ime_pipeline()
        ):
            linalg_experimental_opts += (
                " reassociate-contiguous-row-sums=true"
                f" row-sum-vector-width={options.row_sum_vector_width}"
            )

        subprocess_args = [
            triton_shared_opt_path,
            src_path,
            f"--triton-to-linalg-experimental={linalg_experimental_opts}",
            "--mlir-print-debuginfo",
            "-o",
            dst_path,
        ]

        if _get_sanitizer_type() != "":
            print("Building with sanitizer support...")

            # has to run before the other passes as operates on the tt dialect
            subprocess_args.insert(2, "--add-llvm-debug-info")

        subprocess.check_call(subprocess_args)
        _dump_ir_if_needed([dst_path])
        return Path(dst_path).read_text()


def _optimize_ttsharedir(ttsharedir: str):
    # We don't apply any optimizations now, but we can add passes if needed.
    return ttsharedir


def _targets_riscv(options=None) -> bool:
    target_triple = getattr(options, "target_triple", None)
    return (
        "riscv" in target_triple if target_triple else platform.machine() == "riscv64"
    )


def _vir_vector_bits(options) -> int:
    if _targets_riscv(options):
        return _riscv_codegen_vlen(options)
    triple = getattr(options, "target_triple", None)
    if triple is None and platform.machine() in {"x86_64", "AMD64"}:
        triple = "x86_64-unknown-linux-gnu"
    return _fixed_vector_bits(options, triple or "", _get_llvm_bin_path("opt")) or 128


def _vir_vector_passes(ttsharedir: str, options, bits: int) -> list[str]:
    target_triple = getattr(options, "target_triple", None)
    triple = target_triple or platform.machine()
    riscv = _targets_riscv(options)
    registers = 16 if triple.startswith(("x86_64", "AMD64")) and bits < 512 else 32
    layout = f"target-vector-bits={bits} target-vector-regs={registers}"
    if riscv and target_triple:
        features = {
            feature[1:]: feature[0] == "+"
            for feature in _riscv_target_features(options).split(",")
            if feature.startswith(("+", "-"))
        }
        # LLVM cannot scalarize scalable bf16 vectors on targets without
        # Zvfbfmin. Fixed vectors let it legalize conversions through libcalls.
        uses_bf16 = re.search(r"(?:\b|(?<=x))bf16\b", ttsharedir)
        if features.get("v") and (features.get("zvfbfmin") or not uses_bf16):
            return [
                f"--lower-linalg-to-vir={layout} use-scalable=true",
                f"--lower-vir-to-vector=use-scalable=true rvv-vlen={bits} use-avl-loop=true",
            ]

    # Native RISC-V code generation has no explicit VLEN contract. Fixed
    # vectors keep its objects valid on hardware with other vector lengths.
    return [
        f"--lower-linalg-to-vir={layout}",
        f"--lower-vir-to-vector={layout}",
    ]


def _riscv_target_features(options=None) -> str:
    features = getattr(options, "target_features", None)
    return DEFAULT_LLC_FEATURES if features is None else features


def _riscv_codegen_vlen(options=None) -> int:
    bits = getattr(options, "target_vector_bits", None)
    if bits is not None:
        return bits
    features = _riscv_target_features(options)
    lengths = (
        int(match[1])
        for feature in features.split(",")
        if (match := re.fullmatch(r"\+zvl(\d+)b", feature))
    )
    return max(lengths, default=128)


_RISCV_POLYNOMIAL_MATH_OPS = (
    "exp",
    "expm1",
    "log",
    "log2",
    "log1p",
    "tanh",
    "erf",
    "erfc",
    "sin",
    "cos",
    "atan",
    "atan2",
    "asin",
    "acos",
    "cbrt",
)


def _riscv_polynomial_math_passes(options=None) -> list[str]:
    if _targets_riscv(options):
        ops = ",".join(_RISCV_POLYNOMIAL_MATH_OPS)
        return [f"--polynomial-approximate-math=ops={ops}"]
    return []


_MEMREF_COPY_TYPES = re.compile(r"memref\.copy\b[^\n]*?:\s*([^\n]*)")
_MEMREF_SHAPE = re.compile(r"memref<([^,>]*)")


def _only_static_memref_copies(mlir: str) -> bool:
    # Dynamic copies need SCF loop lowering after conversion to linalg.
    for types in _MEMREF_COPY_TYPES.findall(mlir):
        for shape in _MEMREF_SHAPE.findall(types):
            if "?" in shape or "*" in shape:
                return False
    return True


def _has_dynamic_fp8_copy(mlir: str) -> bool:
    # FP8 uses fixed VIR vectors, whose affine loops cannot represent these
    # dynamic bounds. Keep the existing copy path for this IR shape.
    for types in _MEMREF_COPY_TYPES.findall(mlir):
        for shape in _MEMREF_SHAPE.findall(types):
            if "?" in shape and re.search(r"(?:^|x)f8[A-Za-z0-9]+", shape):
                return True
    return False


def _ttsharedir_to_llir(ttsharedir: str, options=None):
    with tempfile.TemporaryDirectory() as tmpdir:
        ttshared_path = os.path.join(tmpdir, "ttshared.mlir")
        ime_pre_llvm_path = os.path.join(tmpdir, "ime-pre-llvm.mlir")
        standard_pre_llvm_path = os.path.join(tmpdir, "pre-llvm.mlir")
        pre_llvm_transformed_path = os.path.join(tmpdir, "pre-llvm-transformed.mlir")
        atomic_cas_path = os.path.join(tmpdir, "ttshared-atomic-cas.mlir")
        llmlir_path = os.path.join(tmpdir, "ll.mlir")
        llir_path = os.path.join(tmpdir, "ll.ir")
        Path(ttshared_path).write_text(ttsharedir)
        buddy_opt_path = _get_buddy_opt_path()

        if _use_ime_pipeline():
            # ---------------------------------------------------------------
            # IME path: Triton-Shared MLIR → buddy-mlir IME dialect → LLVM IR
            # Lowers linalg.matmul (f16) to ime.vfmadot via buddy-mlir passes,
            # then cross-compiles to a RISC-V ELF object with +xsmtime.
            # ---------------------------------------------------------------
            ime_lowering_passes = [
                # Bufferize tensor ops before IME lowering
                "--empty-tensor-to-alloc-tensor",
                "--one-shot-bufferize=allow-return-allocs-from-loops=true",
                "--buffer-loop-hoisting",
                "--buffer-deallocation-pipeline",
                # Lower linalg.matmul (memref) → ime.vfmadot / ime.vmadot
                "--lower-linalg-to-ime",
                # Lower IME dialect → vector / loop ops
                "--lower-ime",
                # Lower any remaining linalg / affine / SCF ops
                "--convert-linalg-to-loops",
                "--lower-affine",
                "--expand-strided-metadata",
                "--convert-scf-to-cf",
            ]
            llvm_lowering_passes = [
                # Lower to LLVM dialect
                "--convert-cf-to-llvm",
                "--convert-arith-to-llvm",
                "--convert-math-to-llvm",
                "--convert-math-to-libm",
                "--convert-complex-to-llvm",
                "--convert-vector-to-llvm",
                "--convert-index-to-llvm",
                "--convert-func-to-llvm",
                "--memref-expand",
                "--finalize-memref-to-llvm",
                # Lowering memrefs creates more affine.apply ops; run again.
                "--lower-affine",
                "--convert-arith-to-llvm",
                "--reconcile-unrealized-casts",
            ]

            buddy_input_path = ttshared_path
            buddy_passes = [*ime_lowering_passes, *llvm_lowering_passes]
            if "__triton_shared_atomic_cas_" in ttsharedir:
                # LLVM cmpxchg is not bufferizable, so lower helper calls only
                # after Buddy has completed its tensor-to-memref work.
                subprocess.check_call(
                    [
                        buddy_opt_path,
                        ttshared_path,
                        *ime_lowering_passes,
                        "--mlir-print-debuginfo",
                        "-o",
                        ime_pre_llvm_path,
                    ]
                )
                subprocess.check_call(
                    [
                        _get_triton_shared_opt_path(),
                        ime_pre_llvm_path,
                        "--lower-atomic-cas-to-llvm",
                        "--canonicalize",
                        "--mlir-print-debuginfo",
                        "-o",
                        atomic_cas_path,
                    ]
                )
                buddy_input_path = atomic_cas_path
                buddy_passes = llvm_lowering_passes

            subprocess.check_call(
                [
                    buddy_opt_path,
                    buddy_input_path,
                    *buddy_passes,
                    "--mlir-print-debuginfo",
                    "-o",
                    llmlir_path,
                ]
            )
            # LLVM-MLIR → LLVM-IR via buddy-translate (handles buddyext dialect)
            buddy_translate_path = _get_buddy_translate_path()
            subprocess.check_call(
                [
                    buddy_translate_path,
                    "--buddy-to-llvmir",
                    llmlir_path,
                    "-o",
                    llir_path,
                ]
            )
        else:
            # ---------------------------------------------------------------
            # Standard path: buddy-mlir vectorisation → host LLVM IR
            # ---------------------------------------------------------------
            # Split bufferize/loop lowering from LLVM conversion so triton-shared
            # can expand FP8 arith.extf/truncf (and lower atomic CAS helpers)
            # before convert-arith-to-llvm.
            vector_bits = _vir_vector_bits(options)
            bufferization_passes = _riscv_polynomial_math_passes(options)
            if "__triton_shared_atomic_cas_" not in ttsharedir:
                bufferization_passes.extend(
                    [
                        f"--vectorize-masked-stores=vector-bits={vector_bits}",
                        "--linalg-fuse-elementwise-ops",
                        "--crop-neutral-reductions",
                        "--fold-reduction-transposes",
                        "--fuse-reduction-producers",
                    ]
                )
            bufferization_passes.extend(
                [
                    "--empty-tensor-to-alloc-tensor",
                    "--one-shot-bufferize=allow-return-allocs-from-loops=true",
                    "--buffer-loop-hoisting",
                    # Promotion must come first: running deallocation before it
                    # leaves memref.dealloc on buffers that promotion then turns
                    # into allocas, and the generated kernel frees a stack
                    # address.
                    "--promote-buffers-to-stack=max-alloc-size-in-bytes=65536",
                    "--elide-masked-tile-copies",
                    "--stack-temporaries",
                    "--buffer-deallocation-pipeline",
                    f"--lower-strided-copies=vector-bits={vector_bits}",
                ]
            )
            # The strided-copy conversion is a function pass. Run it
            # separately from the module-level bufferization pipeline.
            bufferized_path = os.path.join(tmpdir, "bufferized.mlir")
            copies_path = os.path.join(tmpdir, "bufferized-copies.mlir")
            subprocess.check_call(
                [
                    buddy_opt_path,
                    ttshared_path,
                    *bufferization_passes,
                    "--mlir-print-debuginfo",
                    "-o",
                    bufferized_path,
                ]
            )
            standard_input_path = bufferized_path
            bufferized_ir = Path(bufferized_path).read_text()
            static_copies = _only_static_memref_copies(bufferized_ir)
            dynamic_copy_lowering = False
            if static_copies or not _has_dynamic_fp8_copy(bufferized_ir):
                subprocess.check_call(
                    [
                        buddy_opt_path,
                        bufferized_path,
                        "--pass-pipeline=builtin.module(func.func("
                        "convert-strided-memref-copy-to-linalg))",
                        "--mlir-print-debuginfo",
                        "-o",
                        copies_path,
                    ]
                )
                standard_input_path = copies_path
                dynamic_copy_lowering = not static_copies
            standard_lowering_passes = _vir_vector_passes(
                ttsharedir, options, vector_bits
            )
            standard_lowering_passes.extend(
                [
                    # Dynamic copy bounds are legal SCF values but are not
                    # necessarily affine dimensions; lower them to SCF below.
                    *(
                        []
                        if dynamic_copy_lowering
                        else ["--convert-linalg-to-affine-loops"]
                    ),
                    "--lower-affine",
                    "--convert-linalg-to-loops",
                    "--forward-masked-loads",
                    "--expand-strided-metadata",
                    "--convert-vector-to-scf",
                    "--convert-scf-to-cf",
                ]
            )
            llvm_lowering_passes = [
                "--convert-arith-to-llvm",
                "--convert-math-to-llvm",
                "--convert-math-to-libm",
                "--convert-complex-to-llvm",
                "--convert-vector-to-llvm",
                "--convert-index-to-llvm",
                "--memref-expand",
                "--finalize-memref-to-llvm",
                "--convert-cf-to-llvm",
                "--convert-func-to-llvm",
                "--lower-affine",
                "--convert-arith-to-llvm",
                "--reconcile-unrealized-casts",
            ]
            subprocess.check_call(
                [
                    buddy_opt_path,
                    standard_input_path,
                    *standard_lowering_passes,
                    "--mlir-print-debuginfo",
                    "-o",
                    standard_pre_llvm_path,
                ]
            )
            pre_llvm_transform_passes = ["--expand-float8-conversions"]
            if "__triton_shared_atomic_cas_" in ttsharedir:
                pre_llvm_transform_passes.insert(0, "--lower-atomic-cas-to-llvm")
            subprocess.check_call(
                [
                    _get_triton_shared_opt_path(),
                    standard_pre_llvm_path,
                    *pre_llvm_transform_passes,
                    "--canonicalize",
                    "--mlir-print-debuginfo",
                    "-o",
                    pre_llvm_transformed_path,
                ]
            )
            subprocess.check_call(
                [
                    buddy_opt_path,
                    pre_llvm_transformed_path,
                    *llvm_lowering_passes,
                    "--mlir-print-debuginfo",
                    "-o",
                    llmlir_path,
                ]
            )
            # LLVM-MLIR to LLVM-IR
            mlir_translate_path = _get_llvm_bin_path("mlir-translate")
            subprocess.check_call(
                [
                    mlir_translate_path,
                    llmlir_path,
                    "--mlir-to-llvmir",
                    "-o",
                    llir_path,
                ]
            )

        _dump_ir_if_needed([ttshared_path, llmlir_path, llir_path])
        return Path(llir_path).read_text()


_FADD_INSTRUCTION = re.compile(
    r"^(?P<prefix>\s*%[-\w.$\"]+\s*=\s*fadd)[ \t]+"
    r"(?P<flags>(?:(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)[ \t]+)*)"
    r"(?P<operands>\S.*)$",
    re.MULTILINE,
)


def _enable_fadd_reassociation(llir: str) -> str:
    """Add reassoc only to complete fadd instructions that do not have it."""

    def add_flag(match):
        flags = match.group("flags").split()
        if "fast" in flags or "reassoc" in flags:
            return match.group(0)
        flags.insert(0, "reassoc")
        return f"{match.group('prefix')} {' '.join(flags)} {match.group('operands')}"

    return _FADD_INSTRUCTION.sub(add_flag, llir)


_ATOMIC_LLIR_MARKERS = ("atomicrmw", "cmpxchg", "__triton_shared_atomic_cas_")
_RISC_V_SCALAR_MATH_MARKERS = (
    "@llvm.exp.",
    "@llvm.log.",
    "@llvm.sqrt.",
    "@erff",
    "@expf",
)


def _llir_needs_scalar_riscv_codegen(llir: str) -> bool:
    """Identify kernels whose scalar reduction CFG is unsafe for RVV llc."""
    if any(marker in llir for marker in _ATOMIC_LLIR_MARKERS):
        return True
    if any(marker in llir for marker in _RISC_V_SCALAR_MATH_MARKERS):
        return True
    return (
        len(re.findall(r"=\s*fmul float", llir)) >= 4
        and len(re.findall(r"=\s*fadd float", llir)) >= 4
    )


def _llir_needs_unoptimized_riscv_codegen(llir: str) -> bool:
    """Identify native kernels whose memcpy lowering is unsafe when optimized."""
    # The host RISC-V llc miscompiles fixed-size memcpy emitted for
    # tensor-descriptor block copies at optimization levels above O0.
    return "@llvm.memcpy" in llir or "@memrefCopy" in llir


_LLVM_VALUE = re.compile(r"%[-\w.]+")


def _remove_invalid_stack_frees(llir: str) -> str:
    """Remove frees whose pointer is derived from an LLVM stack allocation."""
    definitions = {
        match.group(1): match.group(2)
        for match in re.finditer(r"^\s*(%[-\w.]+)\s*=\s*(.+)$", llir, re.MULTILINE)
    }
    stack_values = {
        value
        for value, expression in definitions.items()
        if expression.startswith("alloca ")
    }
    changed = True
    while changed:
        changed = False
        for value, expression in definitions.items():
            if value in stack_values:
                continue
            operands = _LLVM_VALUE.findall(expression)
            if any(operand in stack_values for operand in operands):
                stack_values.add(value)
                changed = True

    return re.sub(
        r"^\s*call void @free\(ptr (%[-\w.]+)\)\s*$",
        lambda match: "" if match.group(1) in stack_values else match.group(0),
        llir,
        flags=re.MULTILINE,
    )


def _riscv_tune_args(options=None) -> list[str]:
    tune = getattr(options, "target_tune", None)
    # -mtune selects scheduling and cost models without enabling extensions.
    return [f"-mtune={tune}"] if tune else []


def _optimize_riscv_llir(llir: str, target_triple: str, options=None) -> str:
    """Run the LLVM O3 middle end for an explicit RISC-V target."""
    if getattr(options, "allow_fp_reassoc", False):
        llir = _enable_fadd_reassociation(llir)
    features = _riscv_target_features(options)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        dst_path = os.path.join(tmpdir, "kernel-opt.ll")
        Path(src_path).write_text(llir)
        subprocess.check_call(
            [
                _get_llvm_bin_path("opt"),
                "-O3",
                f"-mtriple={target_triple}",
                f"-mattr={features}",
                *_riscv_tune_args(options),
                "-S",
                src_path,
                "-o",
                dst_path,
            ]
        )
        _dump_ir_if_needed([dst_path])
        return Path(dst_path).read_text()


_ATTR_GROUP = re.compile(r"^attributes\s+#(\d+)\s*=\s*\{(.*?)\}", re.M | re.S)
_DEFINE_HEADER = re.compile(r"^([ \t]*define\b.*?)([ \t]*\{)[ \t]*(?=;|$)", re.M | re.S)
_FUNCTION_NAME = re.compile(r'@(?:"[^"\n]*"|[-\w.$]+)\s*\(')
_IR_TOKEN = re.compile(r'"[^"\n]*"|;[^\n]*|[()]')
_GROUP_REF = re.compile(r'#(\d+)|"[^"\n]*"|;[^\n]*')
_PREFER_WIDTH = re.compile(r'(?<!\S)"prefer-vector-width"(?:\s*=\s*"[^"\n]*")?')


def _prefer_vector_width(llir: str, bits: int) -> str:
    """Set a string attribute on every definition in LLVM's printed IR."""
    attr = f'"prefer-vector-width"="{bits}"'
    used_groups = set()

    def set_reference(match):
        header = match[1]
        name = _FUNCTION_NAME.search(header)
        if name is None:
            raise ValueError("Missing parameter list in LLVM function definition")
        depth = 1
        for token in _IR_TOKEN.finditer(header, name.end()):
            if token[0] == "(":
                depth += 1
            elif token[0] == ")":
                depth -= 1
                if depth == 0:
                    break
        else:
            raise ValueError("Unterminated parameter list in LLVM function definition")
        args_end = token.end()
        tail = _PREFER_WIDTH.sub("", header[args_end:])
        groups = {ref[1] for ref in _GROUP_REF.finditer(tail) if ref[1] is not None}
        if groups:
            used_groups.update(groups)
        else:
            tail = f" {attr}" + tail
        return header[:args_end] + tail + match[2]

    def replace_in_group(match):
        if match[1] not in used_groups:
            return match[0]
        attrs = _PREFER_WIDTH.sub("", match[2]).strip()
        return f"attributes #{match[1]} = {{ {' '.join(filter(None, (attrs, attr)))} }}"

    llir = _DEFINE_HEADER.sub(set_reference, llir)
    return _ATTR_GROUP.sub(replace_in_group, llir)


@functools.lru_cache
def _native_x86_features(opt: str) -> str:
    # Ask LLVM which features its -mcpu=native resolves to.
    probe = subprocess.check_output(
        [
            opt,
            "-mtriple=x86_64-unknown-linux-gnu",
            "-mcpu=native",
            "-passes=no-op-module",
            "-S",
            "-o",
            "-",
        ],
        input="define void @probe() { ret void }\n",
        text=True,
    )
    match = re.search(r'"target-features"="([^"]*)"', probe)
    return match[1] if match else ""


def _fixed_vector_bits(options, triple: str, opt: str) -> int | None:
    bits = getattr(options, "target_vector_bits", None)
    if bits is not None:
        return bits

    features = getattr(options, "target_features", None)
    if triple.startswith("x86_64"):
        if getattr(options, "target_triple", None) is None:
            features = _native_x86_features(opt)
        enabled = set()
        for feature in (features or "").split(","):
            if feature.startswith("+"):
                enabled.add(feature[1:])
            elif feature.startswith("-"):
                enabled.discard(feature[1:])
        if "avx512f" in enabled:
            return 512
        if enabled & {"avx", "avx2"}:
            return 256
        if not getattr(options, "target_cpu", None):
            return 128
    if triple.startswith(("aarch64", "arm64")):
        features = set((features or "").split(","))
        if "+neon" in features and not features & {"+sve", "+sve2"}:
            return 128
    return None


def _optimize_llir(llir: str, options=None):
    # llc's -O3 controls code-generation optimizations but does not run the
    # target-aware LLVM middle-end pipeline.  In particular, scalar linalg
    # loops emitted for elementwise Triton tiles remain scalar unless opt sees
    # the target vector width.  Run the native O3 pipeline for host x86 builds
    # and the O3 pipeline of the explicit RISC-V target for RISC-V objects
    # built with a target triple, with the same features as llc below.
    host_machine = platform.machine()
    target_triple = getattr(options, "target_triple", None)
    if target_triple and "riscv" in target_triple and not _use_ime_pipeline():
        return _optimize_riscv_llir(llir, target_triple, options)
    if target_triple:
        if not target_triple.startswith(("x86_64", "aarch64", "arm64")):
            return llir
        triple = target_triple
    elif host_machine in {"x86_64", "AMD64"}:
        triple = "x86_64-unknown-linux-gnu"
    else:
        return llir

    opt = _get_llvm_bin_path("opt")
    if bits := _fixed_vector_bits(options, triple, opt):
        llir = _prefer_vector_width(llir, bits)

    if getattr(options, "allow_fp_reassoc", False):
        # Per-kernel opt-in for reduction-heavy code whose numerical contract
        # permits reassociation. LLVM otherwise preserves scalar accumulation
        # order and cannot vectorize these loops.
        llir = _enable_fadd_reassociation(llir)

    # The launcher constructs unranked-memref descriptors on its stack and
    # keeps them immutable for the complete kernel call. MLIR lowers access to
    # the descriptor's aligned data pointer as a load through `arg + 8`, but
    # LLVM cannot otherwise prove that stores through the loaded data pointer
    # do not modify the descriptor itself. Mark just those descriptor-field
    # loads invariant so LICM can hoist them and the loop vectorizer can see a
    # normal contiguous load/store loop.
    define = re.search(r"^define\b[^\n]*\((.*)\)[^{]*\{", llir, re.MULTILINE)
    if define:
        pointer_args = set(
            re.findall(r"(?:^|,\s*)ptr(?:\s+[^,%]+)*\s+(%[-\w.]+)", define.group(1))
        )
        descriptor_fields = set()
        for match in re.finditer(
            r"^\s*(%[-\w.]+) = getelementptr(?: inbounds)? i8, "
            r"ptr (%[-\w.]+), i64 8\s*$",
            llir,
            re.MULTILINE,
        ):
            if match.group(2) in pointer_args:
                descriptor_fields.add(match.group(1))
        # Before instcombine, the same second descriptor field is expressed
        # as a one-element GEP on `ptr`. A constant index of one is specific to
        # the two-pointer memref descriptor prefix; user data indexing remains
        # variable or is typed by the pointee element.
        for match in re.finditer(
            r"^\s*(%[-\w.]+) = getelementptr(?: inbounds)? ptr, "
            r"ptr (%[-\w.]+), i(?:32|64) 1\s*$",
            llir,
            re.MULTILINE,
        ):
            # Do not classify an arbitrary one-element user-data GEP as a
            # descriptor field. It must be derived directly from a pointer
            # argument of the generated kernel ABI.
            if match.group(2) in pointer_args:
                descriptor_fields.add(match.group(1))
        if descriptor_fields:
            metadata_ids = [
                int(value) for value in re.findall(r"^!(\d+) =", llir, re.MULTILINE)
            ]
            invariant_id = max(metadata_ids, default=-1) + 1
            fields = "|".join(re.escape(value) for value in descriptor_fields)
            load_pattern = re.compile(
                rf"^(\s*%[-\w.]+ = load ptr, ptr (?:{fields})[^\n]*)(?<!\binvariant\.load !\d)$",
                re.MULTILINE,
            )
            llir, replacements = load_pattern.subn(
                rf"\1, !invariant.load !{invariant_id}", llir
            )
            if replacements:
                llir += f"\n!{invariant_id} = !{{}}\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        dst_path = os.path.join(tmpdir, "kernel-opt.ll")
        Path(src_path).write_text(llir)
        command = [opt, "-O3", f"-mtriple={triple}"]
        if target_triple:
            if cpu := getattr(options, "target_cpu", None):
                command.append(f"-mcpu={cpu}")
            if features := getattr(options, "target_features", None):
                command.append(f"-mattr={features}")
        else:
            command.extend(["-mcpu=native", "-vector-library=LIBMVEC"])
        command.extend(["-S", src_path, "-o", dst_path])
        subprocess.check_call(command)
        _dump_ir_if_needed([dst_path])
        return Path(dst_path).read_text()


def _ttsharedir_to_vectorir(ttsharedir: str):
    with tempfile.TemporaryDirectory() as tmpdir:
        ttshared_path = os.path.join(tmpdir, "ttshared.mlir")
        vector_path = os.path.join(tmpdir, "vector.mlir")
        Path(ttshared_path).write_text(ttsharedir)
        buddy_opt_path = _get_buddy_opt_path()
        subprocess.check_call(
            [
                buddy_opt_path,
                ttshared_path,
                # Note: eliminate-empty-tensors fails when there are multiple func.return ops
                # in a single kernel which are the results of early returns.
                # See python/examples/test_early_return.py for examples.
                # We disable this pass for now since performance on CPU isn't the main
                # focus at the moment.
                # "--eliminate-empty-tensors",
                "--empty-tensor-to-alloc-tensor",
                "--one-shot-bufferize=allow-return-allocs-from-loops=true",
                "--buffer-deallocation-pipeline",
                "--lower-linalg-to-vir",
                "--lower-vir-to-vector=vector-width=16",
                "--cse",
                "--mlir-print-debuginfo",
                "-o",
                vector_path,
            ]
        )
        _dump_ir_if_needed([vector_path])
        return Path(vector_path).read_text()


def _vectorir_to_llir(vectorir: str):
    with tempfile.TemporaryDirectory() as tmpdir:
        vector_path = os.path.join(tmpdir, "vector.mlir")
        transformed_vector_path = os.path.join(tmpdir, "vector-transformed.mlir")
        llmlir_path = os.path.join(tmpdir, "ll.mlir")
        llir_path = os.path.join(tmpdir, "ll.ir")
        Path(vector_path).write_text(vectorir)
        transform_passes = []
        if "__triton_shared_atomic_cas_" in vectorir:
            transform_passes.append("--lower-atomic-cas-to-llvm")
        transform_passes.append("--expand-float8-conversions")
        triton_shared_opt_path = _get_triton_shared_opt_path()
        subprocess.check_call(
            [
                triton_shared_opt_path,
                vector_path,
                *transform_passes,
                "--canonicalize",
                "--mlir-print-debuginfo",
                "-o",
                transformed_vector_path,
            ]
        )
        _dump_ir_if_needed([transformed_vector_path])
        vector_path = transformed_vector_path
        buddy_opt_path = _get_buddy_opt_path()
        # TritonShared-MLIR to LLVM-MLIR
        subprocess.check_call(
            [
                buddy_opt_path,
                vector_path,
                "--convert-linalg-to-affine-loops",
                # Note: eliminate-empty-tensors fails when there are multiple func.return ops
                # in a single kernel which are the results of early returns.
                # See python/examples/test_early_return.py for examples.
                # We disable this pass for now since performance on CPU isn't the main
                # focus at the moment.
                # "--eliminate-empty-tensors",
                # "--empty-tensor-to-alloc-tensor",
                # "--one-shot-bufferize=allow-return-allocs-from-loops=true",
                # "--matmul-vectorization",
                "--expand-strided-metadata",
                "--lower-affine",
                "--convert-math-to-llvm",
                "--convert-math-to-libm",
                "--convert-vector-to-llvm=vector-transpose-lowering=eltwise",
                "--convert-vector-to-scf",
                "--convert-vector-to-llvm=vector-transpose-lowering=eltwise",
                "--convert-ub-to-llvm",
                "--convert-scf-to-cf",
                "--convert-cf-to-llvm",
                "--convert-arith-to-llvm",
                "--convert-complex-to-llvm",
                "--convert-index-to-llvm",
                "--memref-expand",
                "--finalize-memref-to-llvm",
                "--convert-func-to-llvm",
                # Lowering memrefs creates more affine.apply ops.
                # Lowering these affine ops again creates further arith ops,
                # so we have to run these two passes again here.
                "--lower-affine",
                "--convert-arith-to-llvm",
                # Remove all unrealized casts created
                "--reconcile-unrealized-casts",
                "--mlir-print-debuginfo",
                "-o",
                llmlir_path,
            ]
        )

        # LLVM-MLIR to LLVM-IR
        mlir_translate_path = _get_llvm_bin_path("mlir-translate")
        subprocess.check_call(
            [
                mlir_translate_path,
                llmlir_path,
                "--mlir-to-llvmir",
                "-o",
                llir_path,
            ]
        )
        _dump_ir_if_needed([llmlir_path, llir_path])
        return Path(llir_path).read_text()


_LLVM_SYMBOL = r'(?:"([^"]+)"|([A-Za-z$._][A-Za-z0-9$._-]*))'
_LLVM_HELPER_SYMBOLS = {"dealloc_helper"}


def _find_kernel_name(llir: str) -> str:
    """Return the single externally callable function defined in LLVM IR.

    Buffer deallocation may add helper definitions such as ``dealloc_helper``
    to the module.  Helpers are called by the kernel, whereas the kernel is the
    sole definition that is not called from within the module.
    """
    definitions = {
        quoted or unquoted
        for quoted, unquoted in re.findall(
            rf"^define\b[^@\n]*@{_LLVM_SYMBOL}\s*\(", llir, re.MULTILINE
        )
    }
    callees = {
        quoted or unquoted
        for quoted, unquoted in re.findall(
            rf"\b(?:call|invoke)\b[^@\n]*@{_LLVM_SYMBOL}\s*\(", llir
        )
    }
    # LLVM O3 can prove a generated deallocation helper unnecessary and erase
    # all calls without deleting the externally visible helper definition.
    # Such runtime helpers are never Triton kernel entry points.
    candidates = sorted(definitions - callees - _LLVM_HELPER_SYMBOLS)
    if len(candidates) != 1:
        raise RuntimeError(
            "expected exactly one externally callable kernel definition, "
            f"found {candidates}; all definitions: {sorted(definitions)}"
        )
    return candidates[0]


def _llir_to_bin(llir: str, metadata, options=None):
    metadata["name"] = _find_kernel_name(llir)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        dst_path = os.path.join(tmpdir, "kernel.o")
        Path(src_path).write_text(llir)

        sanitizer_type = _get_sanitizer_type()

        if sanitizer_type != "":
            # using a sanitizer
            # invoke pass to append sanitizer attributes
            instrumented_src_path = os.path.join(tmpdir, "kernel-instrumented.ll")

            opt_path = _get_llvm_bin_path("opt")
            top_level_triton_path = os.path.dirname(triton.__file__)
            sanitizer_attributes_pass_path = str(
                next(
                    Path(top_level_triton_path).rglob("libSanitizerAttributes.so"),
                    None,
                )
            )

            if not sanitizer_attributes_pass_path:
                raise Exception("libSanitizerAttributes.so does not exist.")

            subprocess.check_call(
                [
                    opt_path,
                    "-load-pass-plugin",
                    sanitizer_attributes_pass_path,
                    f"-passes=sanitizer-attributes<{sanitizer_type}>",
                    "-S",
                    src_path,
                    "-o",
                    instrumented_src_path,
                ]
            )

            # compile to object file
            clang_path = _get_llvm_bin_path("clang++")

            subprocess_args = [
                clang_path,
                "-c",
                instrumented_src_path,
                "-o",
                dst_path,
            ]

            if sanitizer_type == "asan":
                subprocess_args.extend(
                    ["-g", "-fsanitize=address", "-mllvm", "-asan-stack=0"]
                )
            elif sanitizer_type == "tsan":
                subprocess_args.extend(["-g", "-fsanitize=thread"])

            subprocess.check_call(subprocess_args)
        elif _use_ime_pipeline():
            # IME path: cross-compile to RISC-V with XSMTIME (vfmadot / vmadot).
            # buddy-llc understands the RISC-V IME intrinsics produced by
            # buddy-translate and generates correct machine code.
            buddy_llc_path = _get_buddy_llc_path()
            toolchain = RiscvToolchain.from_env()
            toolchain = replace(
                toolchain, llc_features=f"{toolchain.llc_features},+xsmtime"
            )
            subprocess.check_call(
                toolchain.llc_command(buddy_llc_path, src_path, dst_path)
            )
        else:
            # llc and buddy-llc are the same binary: buddy-mlir ships a copy of the
            # llc from its own LLVM fork, which carries the SpacemiT IME extension.
            llc_path = _get_buddy_llc_path()
            llc_args = [
                llc_path,
                src_path,
                "-filetype=obj",
                "-O3",
                "-relocation-model=pic",
                "-o",
                dst_path,
            ]
            # On RISC-V Linux, the system ABI is lp64d (hardware double-precision float).
            # Without explicitly enabling +f,+d, llc defaults to soft-float, causing
            # "can't link soft-float modules with double-float modules" linker errors.
            target_triple = getattr(options, "target_triple", None)
            if target_triple and target_triple.startswith(
                ("x86_64", "aarch64", "arm64")
            ):
                llc_args.append(f"-mtriple={target_triple}")
                if cpu := options.target_cpu:
                    llc_args.append(f"-mcpu={cpu}")
                if features := options.target_features:
                    llc_args.append(f"-mattr={features}")
            elif target_triple:
                toolchain = replace(
                    RiscvToolchain.from_env(),
                    triple=target_triple,
                    llc_features=(
                        _riscv_target_features(options)
                        if "riscv" in target_triple
                        else options.target_features
                    ),
                )
                llc_args = toolchain.llc_command(llc_path, src_path, dst_path)
                # Match the O3 middle end above with O3 code generation.
                llc_args.insert(2, "-O3")
                if "riscv" in target_triple:
                    llc_args.extend(_riscv_tune_args(options))
            elif platform.machine() == "riscv64":
                # Buffer deallocation can emit free for stack-backed memrefs.
                llir = _remove_invalid_stack_frees(llir)
                Path(src_path).write_text(llir)
                # The host RISC-V llc currently miscompiles several classes
                # of generated Triton IR when optimized (including masked
                # copies and scalar random-number kernels). Keep native
                # codegen unoptimized until those backend issues are fixed.
                #
                # Read the features through RiscvToolchain.from_env() as the
                # cross-compile and IME paths do: the module constant here
                # ignores TRITON_RISCV_LLC_FEATURES, which README.md documents
                # as the override, for the native path every plain @triton.jit
                # call actually takes.
                llc_args = [
                    llc_path,
                    src_path,
                    "-filetype=obj",
                    "-O0",
                    "-relocation-model=pic",
                    f"-mattr={RiscvToolchain.from_env().llc_features}",
                    "-o",
                    dst_path,
                ]
            elif platform.machine() in {"x86_64", "AMD64"}:
                llc_args.extend(["-mcpu=native"])
            subprocess.check_call(llc_args)

        return Path(dst_path).read_bytes()


@dataclass(frozen=True)
class CPUOptions:
    debug: bool = False
    arch: str = None
    # Triton 3.9 reads options.warp_size into the kernel metadata; the value is
    # only used for the num_warps * warp_size thread-count sanity check, which
    # the CPU launcher never trips (n_max_threads = sys.maxsize).
    warp_size: int = 32
    # Triton 3.9's frontend reads these off the backend options: backend_name in
    # the atomic type-checking path (it branches on "hip"), the other two when
    # dot's input precision or fp8 operands are defaulted.
    backend_name: str = "triton_riscv"
    default_dot_input_precision: str = "ieee"
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    num_warps: int = 0
    num_ctas: int = 0
    num_stages: int = 1
    enable_warp_specialization: bool = False
    enable_fp_fusion: bool = False
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    shared: bool = False
    # The RISC-V backend supports fp8_e4m3fn storage/conversion through
    # Triton's fp8e4nv IR type. Keep the list explicit so unsupported fp8
    # variants still fail at frontend type legalization.
    supported_fp8_dtypes: tuple[str] = ("fp8e4nv",)
    allow_fp8e4nv: bool = True
    max_num_imprecise_acc_default: int = 0
    allowed_dot_input_precisions: tuple[str] = ("ieee",)
    sanitize_overflow: bool = True
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    target_triple: str = None
    target_tune: str | None = None
    target_features: str = None
    target_cpu: str | None = None
    openmp_num_threads: int = 0
    allow_fp_reassoc: bool = False
    target_vector_bits: int | None = None
    row_sum_vector_width: int = 16

    def __post_init__(self):
        bits = self.target_vector_bits
        if bits is not None and (bits < 32 or bits & (bits - 1)):
            raise ValueError("target_vector_bits must be a power of two >= 32")
        width = self.row_sum_vector_width
        if type(width) is not int or not 0 < width < 2**63:
            raise ValueError("row_sum_vector_width must be a positive int64")

    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class CPUBackend(BaseBackend):
    binary_ext = "obj"

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend in {"cpu", "boscame"}

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self._aot = BoscameDelegate(target) if target.backend == "boscame" else None

    def export_contract(self, source, **kwargs):
        if self._aot is None:
            raise ValueError("export_contract requires the boscame target")
        return self._aot.export(self, source, **kwargs)

    def parse_options(self, opts) -> Any:
        if self._aot is not None:
            raise ValueError(AOT_ONLY)
        args = {"arch": self.target.arch}
        args.update(
            {k: opts[k] for k in CPUOptions.__dataclass_fields__.keys() if k in opts}
        )
        args.setdefault("openmp_num_threads", _get_openmp_num_threads())
        if (
            os.getenv("TRITON_RISCV_CROSS_COMPILE", "") == "1"
            or _use_ime_pipeline()
            or args.get("target_triple")
        ):
            toolchain = RiscvToolchain.from_env()
            triple = args.get("target_triple") or toolchain.triple
            args["target_triple"] = triple
            if not triple.startswith(("x86_64", "aarch64", "arm64")):
                args.setdefault("target_features", toolchain.llc_features)
        if args.get("target_tune") and (
            "riscv" not in (args.get("target_triple") or "")
            or _use_ime_pipeline()
            or _get_sanitizer_type()
        ):
            raise ValueError("target_tune requires an explicit RISC-V LLVM target")
        return CPUOptions(**args)

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        # Note: We actually don't need any of these except for the name which is
        # used in the launch function in driver.py. Putting these in so we're
        # consistent with other backends
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
            metadata.name,
        )

    # Our compilation pipeline isn't in python like nvidia or amd, no need to load
    # dialects. See `triton_shared.cc`
    def load_dialects(self, ctx):
        return

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        passes.common.add_cse(pm)
        pm.run(mod, "make_ttir")
        return mod

    def add_stages(self, stages, options, language):
        if self._aot is not None:
            raise ValueError(AOT_ONLY)
        stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        stages["ttsharedir"] = lambda src, metadata: _optimize_ttsharedir(
            _ttir_to_ttsharedir(src, options)
        )
        stages["llir"] = lambda src, metadata: _optimize_llir(
            _ttsharedir_to_llir(src, options), options
        )
        stages["obj"] = lambda src, metadata: _llir_to_bin(src, metadata, options)

    @functools.lru_cache  # noqa: B019 -- target is immutable for this backend instance.
    def hash(self):
        return self.target

    def get_module_map(self) -> dict[str, ModuleType]:
        # `triton.language.extra.libdevice` only declares the libdevice surface;
        # a backend has to supply a concrete implementation. The CUDA one emits
        # __nv_* extern_elementwise calls, which triton-shared lowers to MLIR
        # math ops (asin/acos/atan/atan2, pow, log, exp, ...). It is always
        # available: Triton's build includes the NVIDIA backend.
        from triton.language.extra.cuda import libdevice

        return {"triton.language.extra.libdevice": libdevice}
