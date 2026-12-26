import os
from pathlib import Path
from typing import Final, Literal
from unittest.mock import Mock

import pytest
import torch

from . import _k3_bmm
from .bmm import bmm, bmm_out

_ENABLE: Final = "TRITON_RISCV_K3_BMM"
_LIB: Final = "TRITON_RISCV_K3_BMM_LIB"


@pytest.fixture
def load_bmm(monkeypatch: pytest.MonkeyPatch) -> Mock:
    spy = Mock(wraps=_k3_bmm._load_bmm)
    monkeypatch.setattr(_k3_bmm, "_load_bmm", spy)
    return spy


@pytest.fixture
def missing_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    path = str(tmp_path / "absent.so")
    monkeypatch.setenv(_LIB, path)
    monkeypatch.setenv(_ENABLE, "1")
    monkeypatch.setattr(_k3_bmm, "is_k3_host", lambda: True)
    return path


def _inputs(shape: tuple[int, int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    batch, m, n, k = shape
    rng = torch.Generator().manual_seed(37)
    a = torch.randn((batch, m, k), generator=rng, dtype=torch.float32, device="cpu")
    b = torch.randn((batch, k, n), generator=rng, dtype=torch.float32, device="cpu")
    a = (a / 8 + 0.25).half()
    b = (b / 8 - 0.125).half()
    _ = a[1::2].neg_()
    return a, b


def _multiply_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # The K3 BLAS can give incorrect results at odd edges.
    return (a.double()[:, :, :, None] * b.double()[:, None, :, :]).sum(dim=2)


def _assert_result(
    actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype
) -> None:
    assert actual.dtype == dtype
    torch.testing.assert_close(actual.double(), expected, rtol=0.001, atol=0.0001)


def _offset_copy(
    tensor: torch.Tensor, offset: int
) -> tuple[torch.Tensor, torch.Tensor]:
    storage = tensor.new_full((tensor.numel() + offset + 1,), -7)
    view = storage[offset:-1].view_as(tensor)
    _ = view.copy_(tensor)
    return view, storage


@pytest.mark.parametrize("use_out", [False, True], ids=["bmm", "bmm_out"])
@pytest.mark.parametrize(
    "shape, offset, provider",
    [
        pytest.param((8, 256, 256, 256), 4, "ime", id="ime-aligned-offset"),
        pytest.param((2, 32, 16, 32), 0, "rvv", id="rvv-small"),
        pytest.param((4, 128, 64, 64), 0, "rvv", id="rvv-medium"),
        pytest.param((2, 129, 65, 33), 1, "rvv", id="rvv-ragged-offset"),
    ],
)
def test_k3_bmm_uses_native_provider(
    shape: tuple[int, int, int, int],
    offset: int,
    provider: Literal["ime", "rvv"],
    use_out: bool,
    load_bmm: Mock,
) -> None:
    if os.getenv(_ENABLE) != "1" or not _k3_bmm.is_k3_host():
        pytest.skip("requires explicit K3 BMM opt-in on K3")

    a, b = _inputs(shape)
    if offset:
        a, _ = _offset_copy(a, offset)
        b, _ = _offset_copy(b, offset)
    expected = (
        torch.bmm(a.double(), b.double()) if provider == "ime" else _multiply_sum(a, b)
    )

    if use_out:
        out, storage = _offset_copy(a.new_full(expected.shape, float("nan")), offset)
        assert bmm_out(a, b, out) is out
        assert (storage[:offset] == -7).all()
        assert storage[-1].item() == -7
    else:
        out = bmm(a, b)

    assert [entry.args[1] for entry in load_bmm.call_args_list] == [provider]
    _assert_result(out, expected, torch.float16)


@pytest.mark.parametrize(
    "case", ["off", "non-k3", "lhs-stride", "rhs-stride", "fp32", "grad"]
)
@pytest.mark.usefixtures("missing_library")
def test_k3_bmm_falls_back_before_loading(
    case: Literal["off", "non-k3", "lhs-stride", "rhs-stride", "fp32", "grad"],
    monkeypatch: pytest.MonkeyPatch,
    load_bmm: Mock,
) -> None:
    a, b = _inputs((2, 5, 7, 9))
    match case:
        case "off":
            monkeypatch.setenv(_ENABLE, "0")
        case "non-k3":
            monkeypatch.setattr(_k3_bmm, "is_k3_host", lambda: False)
        case "lhs-stride":
            a = a.transpose(1, 2).contiguous().transpose(1, 2)
        case "rhs-stride":
            b = b.transpose(1, 2).contiguous().transpose(1, 2)
        case "fp32":
            a, b = a.float(), b.float()
        case "grad":
            a = a.requires_grad_()
    expected = _multiply_sum(a, b)
    out = a.new_empty(expected.shape)

    _assert_result(bmm(a, b), expected, a.dtype)
    assert bmm_out(a, b, out) is out
    _assert_result(out, expected, a.dtype)
    load_bmm.assert_not_called()


@pytest.mark.usefixtures("missing_library")
def test_k3_bmm_out_strided_destination_falls_back(load_bmm: Mock) -> None:
    a, b = _inputs((2, 5, 7, 9))
    storage = a.new_full((2, 5, 14), -7)
    out = storage[..., ::2]

    assert bmm_out(a, b, out) is out

    _assert_result(out, _multiply_sum(a, b), a.dtype)
    assert (storage[..., 1::2] == -7).all()
    load_bmm.assert_not_called()


@pytest.mark.usefixtures("missing_library")
def test_k3_bmm_declines_lazy_negative_input(load_bmm: Mock) -> None:
    a, b = _inputs((2, 5, 7, 9))
    out = a.new_empty((2, 5, 7))

    assert not _k3_bmm.try_k3_bmm(a._neg_view(), b, out)
    load_bmm.assert_not_called()


@pytest.mark.parametrize("alias_lhs", [True, False], ids=["lhs", "rhs"])
@pytest.mark.usefixtures("missing_library")
def test_k3_bmm_out_handles_partial_input_overlap(
    alias_lhs: bool, load_bmm: Mock
) -> None:
    a, b = _inputs((2, 33, 33, 33))
    operand = a if alias_lhs else b
    storage = operand.new_full((operand.numel() + 4,), -7)
    source = storage[:-4].view_as(operand)
    _ = source.copy_(operand)
    out = storage[3:-1].view_as(operand)
    if alias_lhs:
        a = source
    else:
        b = source
    expected = _multiply_sum(a, b)
    prefix = storage[:3].clone()

    assert bmm_out(a, b, out) is out

    _assert_result(out, expected, a.dtype)
    torch.testing.assert_close(storage[:3], prefix, rtol=0, atol=0)
    assert storage[-1].item() == -7
    load_bmm.assert_not_called()


@pytest.mark.parametrize("failure", ["affinity", "unset", "absent"])
def test_k3_bmm_eligible_inputs_require_affinity_and_library(
    failure: Literal["affinity", "unset", "absent"],
    monkeypatch: pytest.MonkeyPatch,
    missing_library: str,
    load_bmm: Mock,
) -> None:
    cpus = {0} if failure == "affinity" else set(range(8, 16))

    def get_affinity(_pid: int) -> set[int]:
        return cpus

    monkeypatch.setattr(os, "sched_getaffinity", get_affinity)
    if failure == "unset":
        monkeypatch.delenv(_LIB)
    a, b = _inputs((2, 5, 7, 9))
    out = a.new_empty((2, 5, 7))

    with pytest.raises(RuntimeError):
        _ = bmm(a, b)
    with pytest.raises(RuntimeError):
        _ = bmm_out(a, b, out)

    if failure == "absent":
        assert [entry.args for entry in load_bmm.call_args_list] == [
            (missing_library, "rvv")
        ] * 2
    else:
        load_bmm.assert_not_called()
