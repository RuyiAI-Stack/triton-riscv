"""Exercise the standalone verifier without a cross toolchain or QEMU."""

import shutil
import subprocess

import pytest
from triton.backends.triton_shared.riscv import _generate_runner


@pytest.mark.parametrize(
    ("dtype", "ctype"),
    [("*fp32", "float"), ("*fp64", "double")],
)
@pytest.mark.parametrize(
    ("value", "valid"),
    [("NAN", False), ("INFINITY", False), ("1.5", False), ("1.25", True)],
)
def test_runner_float_check(tmp_path, dtype, ctype, value, valid):
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("A host C compiler is required")

    runner = _generate_runner(
        "emit",
        {"out": dtype},
        {"out": [0.0, 0.0]},
        (1,),
        expected={"out": [1.0, 1.0]},
        atol=0.25,
    )
    # Supply a host kernel. Both tolerance boundaries are inclusive.
    source = tmp_path / "runner.c"
    source.write_text(
        runner
        + f"""
#include <math.h>
void emit(int64_t rank, MemRef0 *out, int32_t gx, int32_t gy, int32_t gz,
          int32_t x, int32_t y, int32_t z) {{
    {ctype} *data = out->aligned;
    data[0] = 0.75;
    data[1] = {value};
}}
"""
    )
    binary = tmp_path / "runner"
    subprocess.run([cc, "-O2", source, "-o", binary], check=True)
    result = subprocess.run([binary], capture_output=True, text=True)
    if valid:
        assert result.returncode == 0
        assert "PASS" in result.stdout
    else:
        assert result.returncode == 1
        assert "verification failed: out[1]" in result.stderr
        assert "PASS" not in result.stdout


@pytest.mark.parametrize("name", ["typo", "size", "BLOCK"])
def test_runner_requires_expected_buffer(name):
    with pytest.raises(ValueError, match=name):
        _generate_runner(
            "emit",
            {"out": "*fp32", "size": "i32", "BLOCK": "constexpr"},
            {"out": [0.0], "size": 1},
            (1,),
            expected={name: [1.0]},
        )
