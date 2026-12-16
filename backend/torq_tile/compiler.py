"""Triton floating-point GEMM compilation for the RV64 Linux vector ABI."""

import hashlib
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from triton._C.libtriton import ir
from triton.backends.compiler import BaseBackend, GPUTarget, Language

from ..compiler import CPUBackend, CPUOptions, _ttir_to_ttsharedir
from ..paths import _get_buddy_opt_path, _get_llvm_bin_path, _get_triton_shared_opt_path
from ..riscv import RiscvToolchain, _generate_runner, link_elf
from .link import (
    _compile_source,
    _cxx_linker,
    openmp_flags,
    tile_objects,
    tile_root,
)

TARGET = GPUTarget("rvv", "rv64", 1)


@dataclass(frozen=True)
class RVVOptions(CPUOptions):
    allow_gemm_fp_contract: bool = False
    rvuk_gemm_variant: str | None = None
    num_ctas: int = 1
    num_warps: int = 1
    warp_size: int = 1


def dependency_key(files, settings):
    digest = hashlib.sha256(settings.encode())
    for path in files:
        stat = path.stat()
        digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _lower_tiles(mod, work, options):
    # The launcher owns the OpenMP team for a tiled grid. Single-program
    # kernels can instead parallelize the computation within that program.
    parallel_gemm = bool(openmp_flags()) and "tt.get_program_id" not in str(mod)
    linalg = _ttir_to_ttsharedir(mod)
    input_path = work / "linalg.mlir"
    input_path.write_text(linalg)
    contract = str(options.allow_gemm_fp_contract).lower()
    select = "--rvuk-variant-select=execution-target=rvv"
    if options.rvuk_gemm_variant:
        select += " gemm-variant=" + options.rvuk_gemm_variant
    stages = [
        (
            "dense",
            [
                "--canonicalize",
                f"--fuse-rvuk-gemm-destination=allow-fp-contract={contract}",
                "--canonicalize",
            ],
        ),
        ("tensor-rvuk", [f"--convert-matmul-to-rvuk=allow-fp-contract={contract}"]),
        (
            "bufferized",
            [
                "--linalg-fuse-elementwise-ops",
                "--empty-tensor-to-alloc-tensor",
                "--one-shot-bufferize=allow-return-allocs-from-loops=true",
                "--buffer-deallocation-pipeline",
                "--eliminate-memref-copy",
            ],
        ),
        ("selected-rvuk", [select]),
        (
            "rvv",
            [
                "--convert-rvuk-to-call=parallel=" + str(parallel_gemm).lower(),
                "--canonicalize",
                "--cse",
            ],
        ),
    ]
    for name, passes in stages:
        output = work / f"{name}.mlir"
        subprocess.run(
            [_get_buddy_opt_path(), input_path, *passes, "-o", output], check=True
        )
        input_path = output
    return input_path.read_text()


def _llvm_ir(calls, work):
    source = work / "rvv.mlir"
    source.write_text(calls)
    llvm, ll = work / "llvm.mlir", work / "kernel.ll"
    subprocess.run(
        [
            _get_buddy_opt_path(),
            source,
            "--pass-pipeline=builtin.module(func.func(convert-strided-memref-copy-to-linalg))",
            "-o",
            work / "copies.mlir",
        ],
        check=True,
    )
    subprocess.run(
        [
            _get_buddy_opt_path(),
            work / "copies.mlir",
            "--convert-linalg-to-loops",
            "--expand-strided-metadata",
            "--lower-affine",
            "--convert-scf-to-cf",
            "--convert-math-to-llvm",
            "--convert-vector-to-llvm",
            "--convert-index-to-llvm",
            "--memref-expand",
            "--finalize-memref-to-llvm",
            "--convert-cf-to-llvm",
            "--convert-func-to-llvm",
            "--lower-affine",
            "--convert-arith-to-llvm",
            "--reconcile-unrealized-casts",
            "-o",
            llvm,
        ],
        check=True,
    )
    subprocess.run(
        [_get_llvm_bin_path("mlir-translate"), llvm, "--mlir-to-llvmir", "-o", ll],
        check=True,
    )
    return ll.read_text()


def _objects(llvm_ir, work, tools):
    source, obj = work / "kernel.ll", work / "kernel.o"
    source.write_text(llvm_ir)
    optimized = work / "optimized.ll"
    subprocess.run(
        [
            _get_llvm_bin_path("opt"),
            "-passes=default<O3>",
            f"-mtriple={tools.triple}",
            f"-mattr={tools.llc_features}",
            "-S",
            source,
            "-o",
            optimized,
        ],
        check=True,
    )
    subprocess.run(
        [
            *tools.llc_command(_get_llvm_bin_path("llc"), optimized, obj),
            f"-target-abi={tools.mabi}",
        ],
        check=True,
    )
    return [obj, *tile_objects(llvm_ir, work, tools)]


@lru_cache
def _compiler_hash(tools, root, executables, dense_flags):
    package = Path(__file__).resolve().parent
    files = sorted(package.glob("*.py"))
    files.extend(package.parent / name for name in ("compiler.py", "riscv.py"))
    files.extend(Path(exe) for exe in executables)
    for group in ("gemm_f16_f16", "gemm_f32_f32", "gemm_f32_f16"):
        files.extend(sorted((root / "src/gemm" / group).rglob("*_rvv.cpp")))
        files.extend(sorted((root / "src/gemm" / group).rglob("*.h")))
    files.extend(sorted((root / "src/common").rglob("*.h")))
    return dependency_key(
        files,
        repr(
            (
                tools.triple,
                tools.march,
                tools.mabi,
                tools.llc_features,
                tools.sysroot,
                dense_flags,
            )
        ),
    )


def _adapter(name, types):
    """Adapt pointer/length and scalar words to the lowered unranked memref ABI."""
    c_types = {
        "i1": "_Bool",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "f32": "float",
        "f64": "double",
    }
    params, args, setup = [], [], []
    word = 0
    for i, ty in enumerate(types):
        if ty.startswith("*"):
            params.extend(("int64_t", "MemRef *"))
            setup.append(f"void *p{i} = (void *)(uintptr_t)words[{word}];")
            setup.append(f"MemRef m{i} = {{p{i}, p{i}, 0, words[{word + 1}], 1}};")
            args.extend(("1", f"&m{i}"))
            word += 2
        else:
            if ty not in c_types:
                raise ValueError(f"Unsupported RVV scalar argument: {ty}")
            c_type = c_types[ty]
            params.append(c_type)
            setup.extend(
                [
                    f"{c_type} s{i};",
                    f"__builtin_memcpy(&s{i}, words+{word}, sizeof(s{i}));",
                ]
            )
            args.append(f"s{i}")
            word += 1
    params += ["int32_t"] * 6
    args += ["gx", "gy", "gz", "x", "y", "z"]
    # Use an internal C identifier so kernel names cannot shadow local variables.
    return "\n".join(
        [
            "#include <stdint.h>",
            "typedef struct { void *base, *data; int64_t offset, size, stride; } MemRef;",
            f'extern void kernel({", ".join(params)}) __asm__("{name}");',
            f"const uint64_t rvv_arg_words = {word + 3};",
            "void rvv_invoke(const uint64_t *words) {",
            *("  " + line for line in setup),
            f"  int32_t gx = words[{word}], gy = words[{word + 1}], gz = words[{word + 2}];",
            "#ifdef _OPENMP",
            "  if (gx == 1 && gy == 1 && gz == 1) {",
            f"    kernel({', '.join(args[:-3])}, 0, 0, 0);",
            "    return;",
            "  }",
            "#pragma omp parallel for collapse(3) schedule(static)",
            "#endif",
            "  for (int32_t x = 0; x < gx; ++x)",
            "    for (int32_t y = 0; y < gy; ++y)",
            "      for (int32_t z = 0; z < gz; ++z)",
            f"        kernel({', '.join(args)});",
            "}",
        ]
    )


class RVVBackend(BaseBackend):
    binary_ext = "so"
    get_codegen_implementation = CPUBackend.get_codegen_implementation
    get_module_map = CPUBackend.get_module_map
    load_dialects = CPUBackend.load_dialects

    @staticmethod
    def supports_target(target):
        return target.backend == "rvv"

    def parse_options(self, options):
        fields = RVVOptions.__dataclass_fields__
        settings = {key: val for key, val in options.items() if key in fields}
        opts = RVVOptions(**settings)
        if opts.rvuk_gemm_variant is not None and not re.fullmatch(
            r"[A-Za-z0-9_]+", opts.rvuk_gemm_variant
        ):
            raise ValueError("rvuk_gemm_variant must identify a registered variant")
        if opts.num_warps != 1 or opts.num_ctas != 1 or opts.warp_size != 1:
            raise ValueError("RVV uses one worker per program")
        return opts

    def hash(self):
        tools = RiscvToolchain.from_env()
        return _compiler_hash(
            tools,
            tile_root().resolve(),
            (
                tools.linker(),
                _cxx_linker(tools),
                _get_buddy_opt_path(),
                _get_triton_shared_opt_path(),
                _get_llvm_bin_path("llc"),
                _get_llvm_bin_path("opt"),
                _get_llvm_bin_path("mlir-translate"),
            ),
            openmp_flags(),
        )

    def pack_metadata(self, metadata):
        return ()

    def optimize(self, mod, meta, options):
        builder = ir.builder(mod.context)
        mod.set_attr(
            "triton_shared.target", builder.get_string_attr(self.target.backend)
        )
        return CPUBackend.make_ttir(mod, meta, options)

    def add_stages(self, stages, options, language):
        if language != Language.TRITON:
            raise ValueError("RVV requires a Triton kernel")

        def lower(mod, meta):
            name = mod.get_entry_func_name()
            if not re.fullmatch(r"[A-Za-z_]\w*", name, re.ASCII):
                raise ValueError(f"Invalid C entry name {name!r}")
            meta["name"] = name
            meta["arg_types"] = mod.get_function_signature(mod.get_function(name))
            with tempfile.TemporaryDirectory() as tmp:
                return _lower_tiles(mod, Path(tmp), options)

        def llvm(calls, meta):
            with tempfile.TemporaryDirectory() as tmp:
                return _llvm_ir(calls, Path(tmp))

        def library(ll, meta):
            tools = RiscvToolchain.from_env()
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                objects = _objects(ll, work, tools)
                entry, wrapper = work / "entry.c", work / "entry.o"
                entry.write_text(_adapter(meta["name"], meta["arg_types"]))
                _compile_source(
                    tools.linker(), entry, wrapper, tools, "-fPIC", *openmp_flags()
                )
                lib = link_elf(
                    objects,
                    [wrapper],
                    work / "kernel.so",
                    toolchain=replace(tools, cc=_cxx_linker(tools)),
                    static=False,
                    extra_args=(
                        "-shared",
                        "-Wl,-z,defs,-Bsymbolic-functions",
                        "-lm",
                        *openmp_flags(),
                    ),
                )
                return lib.read_bytes()

        stages.update(
            ttir=lambda mod, meta: self.optimize(mod, meta, options),
            rvvir=lower,
            llir=llvm,
            so=library,
        )


def compile_to_elf(
    source,
    arguments,
    grid,
    output,
    *,
    expected=None,
    atol=1e-5,
    artifact_dir=None,
    options=None,
):
    """Build a standalone RV64 executable from a Triton ASTSource and host arrays."""
    backend = RVVBackend(TARGET)
    options = backend.parse_options({**(options or {}), **source.parse_options()})
    context = ir.context()
    ir.load_dialects(context)
    mod = source.make_ir(
        TARGET, options, backend.get_codegen_implementation(options), {}, context
    )
    mod = backend.optimize(mod, None, options)
    tools = RiscvToolchain.from_env()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(artifact_dir or tmp)
        work.mkdir(exist_ok=True, parents=True)
        calls = _lower_tiles(mod, work, options)
        objects = _objects(_llvm_ir(calls, work), work, tools)
        entry, runner = work / "runner.c", work / "runner.o"
        entry.write_text(
            _generate_runner(
                mod.get_entry_func_name(),
                source.signature,
                arguments,
                grid,
                expected,
                atol,
            )
        )
        _compile_source(tools.linker(), entry, runner, tools)
        return link_elf(
            objects,
            [runner],
            output,
            toolchain=replace(tools, cc=_cxx_linker(tools)),
            extra_args=("-lm", *openmp_flags()),
        )
