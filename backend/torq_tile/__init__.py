"""RVV offline compilation and opt-in Triton JIT."""

from .compiler import compile_to_elf


def enable_rvv():
    """Select RVV for subsequent Triton launches."""
    from triton.backends import Backend, backends
    from triton.runtime import driver

    from .driver import RVVJITDriver
    from .compiler import RVVBackend

    active = RVVJITDriver()
    backends["rvv"] = Backend(RVVBackend, RVVJITDriver)
    driver.set_active(active)
    return active


__all__ = ["compile_to_elf", "enable_rvv"]
