"""Verify the wheel launcher's grid ABI, pointer lifetime and hook order."""

# RUN: %PYTHON %s
import ctypes
import os
from types import SimpleNamespace
from unittest.mock import patch

from triton.backends.riscv import driver as riscv_driver
from triton.backends.riscv import wheel_launcher as launcher


def check():
    events = []

    def kernel(rank, descriptor, scalar, gx, gy, gz, x, y, z):
        memref = ctypes.cast(descriptor, ctypes.POINTER(launcher._MemRef)).contents
        assert (rank, memref.allocated, memref.aligned, memref.offset) == (
            0,
            123,
            123,
            0,
        )
        assert scalar == 2.5 and (gx, gy, gz) == (2, 2, 1)
        events.append((x, y, z))

    src = SimpleNamespace(
        constants={},
        signature={0: "*fp32", 1: "fp32", 2: "constexpr"},
        fn=SimpleNamespace(arg_names=["ptr", "scalar", "BLOCK"]),
    )
    args = (
        2,
        2,
        1,
        None,
        b"object",
        (None,) * 6 + ("kernel",),
        "metadata",
        lambda meta: events.append(("enter", meta)),
        lambda meta: events.append(("exit", meta)),
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "OMP_NUM_THREADS",
            "TRITON_RISCV_OPENMP_THREADS",
            "TRITON_SHARED_SANITIZER_TYPE",
        )
    }
    # Even when g++ is present on PATH, missing Python.h must select wheel_launcher
    # instead of failing inside g++ C-extension compilation.
    with (
        patch.dict(os.environ, clean_env, clear=True),
        patch.object(riscv_driver.platform, "system", return_value="Linux"),
        patch.object(riscv_driver.shutil, "which", return_value="/usr/bin/g++"),
        patch.object(
            riscv_driver, "_python_include_dir", return_value="/nonexistent/include"
        ),
        patch.object(launcher, "_kernel", return_value=kernel),
    ):
        cpu_launcher = riscv_driver.CPULauncher(src, None)
        cpu_launcher(*args, 123, 2.5, 17)
        assert events == [
            ("enter", "metadata"),
            (0, 0, 0),
            (0, 1, 0),
            (1, 0, 0),
            (1, 1, 0),
            ("exit", "metadata"),
        ]
        for address in (-1, 1 << 100):
            try:
                cpu_launcher(*args, address, 2.5, 17)
            except OverflowError:
                continue
            raise AssertionError("out-of-range pointer accepted")

        # Enabling OpenMP after CPULauncher construction must fail on launch
        # rather than silently running serially.
        with patch.dict(os.environ, {"TRITON_RISCV_OPENMP_THREADS": "2"}):
            try:
                cpu_launcher(*args, 123, 2.5, 17)
            except RuntimeError as exc:
                assert "Python.h" in str(exc)
            else:
                raise AssertionError("parallel env after compile accepted")


check()
