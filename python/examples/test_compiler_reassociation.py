from types import SimpleNamespace
import platform

import pytest
import torch
import triton
import triton.language as tl

from triton.backends.triton_shared.compiler import _optimize_llir
from triton.backends.triton_shared.driver import CPUDriver


REDUCTION_IR = """
define float @reduce(ptr %p, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%next, %loop]
  %sum = phi float [0.0, %entry], [%acc, %loop]
  %q = getelementptr float, ptr %p, i64 %i
  %x = load float, ptr %q
  %acc = fadd float %sum, %x
  %next = add i64 %i, 1
  %cond = icmp ult i64 %next, %n
  br i1 %cond, label %loop, label %exit
exit:
  ret float %acc
}
"""


@pytest.mark.parametrize("enabled", [False, True])
def test_riscv_reduction_reassociation_requires_opt_in(
    enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRITON_RISCV_USE_IME", raising=False)
    options = SimpleNamespace(
        target_triple="riscv64-unknown-linux-gnu", allow_fp_reassoc=enabled
    )

    optimized = _optimize_llir(REDUCTION_IR, options)

    assert ("reassoc" in optimized) == enabled
    assert "nnan" not in optimized
    assert "ninf" not in optimized


@triton.jit
def _sum_reassociated(x, out, N: tl.constexpr):
    total = 0.0
    for offset in tl.range(0, N):
        total += tl.load(x + offset)
    tl.store(out, total)


@pytest.mark.parametrize("size", [1, 17, 65536, 4194304])
def test_reassociated_sum_preserves_biased_input_accuracy(size: int) -> None:
    triton.runtime.driver.set_active(CPUDriver())
    indices = torch.arange(size, dtype=torch.float64)
    x = (-4.0 + indices * (10.0 / max(1, size - 1))).float()
    expected = x.double().sum().float()
    actual = torch.empty((), dtype=torch.float32)

    options = {"allow_fp_reassoc": True}
    if platform.machine() == "riscv64":
        options["target_triple"] = "riscv64-unknown-linux-gnu"
    _sum_reassociated[(1,)](x, actual, size, **options)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
