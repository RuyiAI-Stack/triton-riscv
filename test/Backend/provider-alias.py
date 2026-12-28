"""The legacy module path and selector resolve to one registered compiler."""

# RUN: %PYTHON %s
import importlib
import os
import sys
import warnings

from triton.backends import backends
from triton.runtime.driver import _create_driver


def check(registry):
    old, new = "triton_shared", "riscv"
    registered = [name for name in (old, new) if name in registry]
    assert registered
    pkg = importlib.import_module(f"triton.backends.{registered[0]}")
    before = len(sys.meta_path)
    importlib.reload(pkg)
    assert len(sys.meta_path) == before
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", DeprecationWarning)
        modules = [
            importlib.import_module(f"triton.backends.{name}.driver")
            for name in (old, new)
        ]
        os.environ["TRITON_DEFAULT_BACKEND"] = old
        driver = _create_driver()
        assert type(driver) is modules[0].CPUDriver
        if len(registered) == 2:
            assert modules[0] is not modules[1]
            assert not any("TRITON_DEFAULT_BACKEND" in str(w.message) for w in seen)
        else:
            assert modules[0] is modules[1]
            if registered == [new]:
                assert any("triton.backends.riscv" in str(w.message) for w in seen)
                assert any("TRITON_DEFAULT_BACKEND" in str(w.message) for w in seen)
    print("registered", registered, "selected", type(driver).__module__)


check(backends)
