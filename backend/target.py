"""JIT compiler identity. Tensor devices remain cpu; boscame is a separate AOT ABI."""

from triton.backends.compiler import GPUTarget

RISCV_TARGET = "riscv"


def host_target():
    return GPUTarget(RISCV_TARGET, 0, 0)
