"""Run the README CPU example from an installed wheel with a cold cache."""

import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile


def main():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    section = readme.read_text().split("### RISC-V CPU\n", 1)[1]
    code = re.search(r"```py\n(.*?)```", section, re.DOTALL).group(1)
    selectors = (
        (None, "riscv", "triton_shared")
        if platform.machine().lower().startswith("riscv")
        else ("riscv", "triton_shared")
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        program = root / "gemm.py"
        program.write_text(
            "import sys\nfrom pathlib import Path\nimport torch\nimport triton\n"
            "assert Path(triton.__file__).resolve().is_relative_to(Path(sys.prefix))\n"
            "from importlib.metadata import entry_points\n"
            "from triton._C import libtriton\n"
            "entries = entry_points(group='triton.backends', name='riscv')\n"
            "assert len(entries) == 1 and hasattr(libtriton, 'riscv')\n"
            "torch.manual_seed(1234)\n" + code + "\nexpected = a @ b\n"
            "torch.testing.assert_close(c, expected, rtol=1e-3, atol=1e-3)\n"
            "assert device.type == 'cpu' and target.backend == 'riscv'\n"
            "print('elements', c.numel(), 'max_abs_error', (c-expected).abs().max().item())\n"
        )
        for selector in selectors:
            env = {
                key: val
                for key, val in os.environ.items()
                if not key.startswith(("TRITON_", "PYTHON"))
                and key
                not in {"LLVM_BINARY_DIR", "BUDDY_MLIR_BINARY_DIR", "OMP_NUM_THREADS"}
            }
            env.update(PATH=str(root), TRITON_CACHE_DIR=str(root / f"cache-{selector}"))
            if selector:
                env["TRITON_DEFAULT_BACKEND"] = selector
            print(f"selector={selector!r}", flush=True)
            proc = subprocess.run(
                [sys.executable, "-I", "-Wdefault::DeprecationWarning", program],
                cwd=root,
                env=env,
                check=True,
                stderr=subprocess.PIPE,
                text=True,
            )
            if selector == "triton_shared":
                assert "DeprecationWarning" in proc.stderr, proc.stderr


if __name__ == "__main__":
    main()
