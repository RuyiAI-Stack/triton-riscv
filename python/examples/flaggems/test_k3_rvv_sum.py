import os
from pathlib import Path

import pytest
import torch

from ._k3_rvv_sum import is_k3_host
from .sum import sum, sum_out


def _require_native_k3() -> None:
    if os.getenv("TRITON_RISCV_K3_RVV_SUM") != "1" or not is_k3_host():
        pytest.skip("requires explicit K3 RVV sum opt-in and aix")


def test_k3_rvv_sum_uneven_blocks_and_tail() -> None:
    _require_native_k3()
    # Uneven block distribution across eight workers, plus a scalar tail.
    size = 65536 + 3 * 256 + 17
    x = (torch.arange(size, dtype=torch.float32) % 31 + 1) / 8
    expected = torch.sum(x.to(torch.float64)).to(torch.float32)

    torch.testing.assert_close(sum(x), expected, rtol=0, atol=0)
    out = torch.full((), -1.0, dtype=torch.float32)
    assert sum_out(x, dtype=torch.float32, out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_k3_rvv_sum_cancellation() -> None:
    _require_native_k3()
    x = torch.tensor([1, -1, 1.000244140625, -1], dtype=torch.float32).repeat(262144)

    expected = torch.tensor(64.0, dtype=torch.float32)
    torch.testing.assert_close(sum(x), expected, rtol=0, atol=1e-3)


def test_k3_rvv_sum_out_aliases_input_tail() -> None:
    _require_native_k3()
    storage = torch.ones(65538, dtype=torch.float32)
    storage[0] = -1000
    x = storage[1:]
    x[-1] = 13
    out = x[-1]

    result = sum_out(x, out=out)

    assert result is out
    assert out.item() == 65536 + 13


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_k3_rvv_sum_nonfinite_tail(value: float) -> None:
    _require_native_k3()
    x = torch.ones(65537, dtype=torch.float32)
    x[-1] = value

    expected = torch.tensor(value, dtype=torch.float32)
    torch.testing.assert_close(sum(x), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("missing_path", [True, False], ids=["absent", "unset"])
def test_k3_rvv_sum_requires_helper(
    missing_path: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _require_native_k3()
    if missing_path:
        monkeypatch.setenv("TRITON_RISCV_K3_RVV_SUM_LIB", str(tmp_path / "absent.so"))
        error = "Cannot load"
    else:
        monkeypatch.delenv("TRITON_RISCV_K3_RVV_SUM_LIB", raising=False)
        error = "TRITON_RISCV_K3_RVV_SUM_LIB"
    x = torch.ones(65536, dtype=torch.float32)
    out = torch.empty((), dtype=torch.float32)

    with pytest.raises(RuntimeError, match=error):
        sum(x)
    with pytest.raises(RuntimeError, match=error):
        sum_out(x, dtype=torch.float32, out=out)


@pytest.mark.parametrize(
    "case", ["disabled", "non_k3", "small", "layout", "dtype", "result_dtype", "grad"]
)
def test_k3_rvv_sum_outside_contract_uses_triton(
    case: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if case == "non_k3" and is_k3_host():
        pytest.skip("non-K3 control")
    size = 65535 if case == "small" else 65536
    x = torch.arange(size, dtype=torch.float32) % 31 + 1
    if case == "layout":
        x = (torch.arange(2 * size, dtype=torch.float32) % 31 + 1)[::2]
        assert not x.is_contiguous()
    if case == "dtype":
        x = x.to(torch.int32)
    if case == "grad":
        x.requires_grad_()
    dtype = torch.float64 if case == "result_dtype" else None
    with monkeypatch.context() as baseline:
        baseline.delenv("TRITON_RISCV_K3_RVV_SUM", raising=False)
        expected = sum(x, dtype=dtype)

    monkeypatch.setenv("TRITON_RISCV_K3_RVV_SUM_LIB", str(tmp_path / "absent.so"))
    monkeypatch.setenv("TRITON_RISCV_K3_RVV_SUM", "0" if case == "disabled" else "1")

    actual = sum(x, dtype=dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.requires_grad == expected.requires_grad
    out = torch.empty_like(expected)
    assert sum_out(x, dtype=dtype, out=out) is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
