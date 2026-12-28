"""Link the RV64 object with the RVV variants selected by Buddy."""

import os
import re
import subprocess
from pathlib import Path

from .. import riscv


def _cxx_linker(toolchain):
    cc = toolchain.linker()
    name = Path(cc).name
    if re.search(r"gcc(?:-[\d.]+)?$", name):
        candidate = str(Path(cc).with_name(name.replace("gcc", "g++")))
    elif "clang" in name:
        candidate = str(Path(cc).with_name(name.replace("clang", "clang++")))
    else:
        candidate = f"{toolchain.triple}-g++"
    return riscv._find_tool(
        os.getenv("TRITON_RISCV_CXX"),
        (candidate,),
        "RISC-V C++ compiler; set TRITON_RISCV_CXX",
    )


def _compile_source(compiler, source, output, toolchain, *flags):
    command = [compiler]
    if "clang" in Path(compiler).name:
        command.append(f"--target={toolchain.triple}")
    if toolchain.sysroot:
        command.append(f"--sysroot={toolchain.sysroot}")
    command += [f"-march={toolchain.march}", f"-mabi={toolchain.mabi}", "-O2"]
    subprocess.run([*command, *flags, "-c", source, "-o", output], check=True)


def tile_root():
    default = Path(__file__).resolve().parents[3] / "torq-tile"
    return Path(os.environ.get("TORQ_TILE_ROOT", default))


def openmp_flags():
    return ("-fopenmp",) if os.getenv("TRITON_RVV_OPENMP") == "1" else ()


def tile_objects(llvm_ir, directory, tools):
    # Each torq-tile variant exports its tqt_* C functions from one source file.
    symbols = set(re.findall(r"@(tqt_\w+)\(", llvm_ir))
    variants = set()
    for symbol in symbols:
        match = re.fullmatch(
            r"tqt_(?:run(?:_(?:a|b|bt)_pack)?|get_[nm]_step)_((?:s?gemm)_\w+_rvv)",
            symbol,
        )
        if not match:
            raise ValueError(f"Unknown torq-tile entry point {symbol}")
        variants.add(match[1])
    objects = []
    root = tile_root()
    for variant in sorted(variants):
        sources = list((root / "src/gemm").glob(f"*/*/tqt_{variant}.cpp"))
        if len(sources) != 1:
            raise ValueError(f"Expected one implementation of {variant} under {root}")
        obj = directory / f"{variant}.o"
        flags = ("-O3", "-funroll-loops")
        _compile_source(
            _cxx_linker(tools),
            sources[0],
            obj,
            tools,
            *flags,
            "-std=c++17",
            "-fPIC",
            f"-I{root}",
        )
        objects.append(obj)
    return objects
