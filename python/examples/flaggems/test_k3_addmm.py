import os
from pathlib import Path
from typing import Final, Literal, assert_never, get_args
from unittest.mock import Mock

import pytest
import torch

from . import _k3_addmm
from .addmm import addmm, addmm_out

_ENABLE: Final = "TRITON_RISCV_K3_ADDMM"
_LIB: Final = "TRITON_RISCV_K3_ADDMM_LIB"
_ALIGNED_SHAPE: Final = (256, 256, 256)
_SENTINEL: Final = -7.0


@pytest.fixture
def load_addmm(monkeypatch: pytest.MonkeyPatch) -> Mock:
    spy = Mock(wraps=_k3_addmm._load_addmm)
    monkeypatch.setattr(_k3_addmm, "_load_addmm", spy)
    return spy


@pytest.fixture
def missing_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    path = str(tmp_path / "absent.so")
    monkeypatch.setenv(_ENABLE, "1")
    monkeypatch.setenv(_LIB, path)
    monkeypatch.setattr(_k3_addmm, "is_k3_host", lambda: True)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda _pid: set(range(8, 16)), raising=False
    )
    return path


def _inputs(
    shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n, k = shape
    rows = 1 + (torch.arange(m, device="cpu") % 17).float() / 16
    columns = 1 + torch.arange(n, dtype=torch.float32, device="cpu") / 16
    residual = (torch.arange(n, device="cpu") % 7 + 1).float() * 2**-12
    mat1 = torch.zeros((m, k), dtype=torch.float16, device="cpu")
    mat2 = torch.zeros((k, n), dtype=torch.float16, device="cpu")
    mat1[:, 0] = rows
    mat1[:, -1] = 1
    mat2[0] = columns
    mat2[-1] = residual
    return -columns.half(), mat1, mat2, rows[:, None] * columns + residual


@pytest.mark.parametrize("use_out", [False, True], ids=["addmm", "addmm_out"])
@pytest.mark.parametrize(
    "shape",
    [_ALIGNED_SHAPE, (272, 288, 264)],
    ids=["square", "asymmetric-odd-k-panels"],
)
def test_k3_addmm_native_preserves_bias_residual_and_columns(
    shape: tuple[int, int, int], use_out: bool, load_addmm: Mock
) -> None:
    if os.getenv(_ENABLE) != "1" or not _k3_addmm.is_k3_host():
        pytest.skip("requires explicit K3 addmm opt-in on K3")

    bias, mat1, mat2, product = _inputs(shape)
    # At [0, 0], narrowing 1 + 2**-12 before adding -1 would erase the residual.
    expected = (product + bias.float()).half()

    if use_out:
        storage = bias.new_full((expected.numel() + 8,), _SENTINEL)
        out = storage[4:-4].view_as(expected)
        assert out.data_ptr() % 8 == 0
        assert addmm_out(bias, mat1, mat2, out=out) is out
        assert (storage[:4] == _SENTINEL).all()
        assert (storage[-4:] == _SENTINEL).all()
    else:
        out = addmm(bias, mat1, mat2)

    load_addmm.assert_called_once()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


_FallbackCase = Literal[
    "disabled",
    "non-host",
    "alpha",
    "beta",
    "matrix-bias",
    "k-tail",
    "lhs-stride",
    "rhs-stride",
    "out-stride",
    "out-misaligned",
]


@pytest.mark.parametrize("case", get_args(_FallbackCase))
@pytest.mark.usefixtures("missing_library")
def test_k3_addmm_falls_back_before_loading(
    case: _FallbackCase, monkeypatch: pytest.MonkeyPatch, load_addmm: Mock
) -> None:
    shape = (256, 256, 257) if case == "k-tail" else _ALIGNED_SHAPE
    bias, mat1, mat2, product = _inputs(shape)
    out = bias.new_empty(product.shape)
    alpha, beta = 1.0, 1.0
    match case:
        case "disabled":
            monkeypatch.setenv(_ENABLE, "0")
        case "non-host":
            monkeypatch.setattr(_k3_addmm, "is_k3_host", lambda: False)
        case "alpha":
            alpha = 0.5
        case "beta":
            beta = 2.0
        case "matrix-bias":
            bias = bias + (torch.arange(shape[0], device="cpu") % 3)[:, None] / 8
            bias = bias.half()
        case "k-tail":
            pass
        case "lhs-stride":
            mat1 = mat1.T.contiguous().T
        case "rhs-stride":
            mat2 = mat2.T.contiguous().T
        case "out-stride":
            out = bias.new_empty((shape[0], 2 * shape[1]))[:, ::2]
        case "out-misaligned":
            out = bias.new_empty((product.numel() + 1,))[1:].view_as(product)
            assert out.data_ptr() % 8 != 0
        case unreachable:
            assert_never(unreachable)
    expected = (alpha * product + beta * bias.float()).half()

    assert addmm_out(bias, mat1, mat2, alpha=alpha, beta=beta, out=out) is out

    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    load_addmm.assert_not_called()


@pytest.mark.parametrize("enable_k3", [False, True], ids=["default-unset", "enabled"])
@pytest.mark.usefixtures("missing_library")
def test_k3_addmm_out_falls_back_for_aligned_partial_bias_overlap(
    enable_k3: bool, monkeypatch: pytest.MonkeyPatch, load_addmm: Mock
) -> None:
    if not enable_k3:
        monkeypatch.delenv(_ENABLE)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    bias, mat1, mat2, product = _inputs(_ALIGNED_SHAPE)
    storage = bias.new_full((product.numel() + 8,), _SENTINEL)
    source = storage[: bias.numel()]
    _ = source.copy_(bias)
    out = storage[4:-4].view_as(product)
    assert source.data_ptr() % 8 == out.data_ptr() % 8 == 0
    expected = (product + bias.float()).half()

    assert addmm_out(source, mat1, mat2, out=out) is out

    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage[:4], bias[:4], rtol=0, atol=0)
    assert (storage[-4:] == _SENTINEL).all()
    load_addmm.assert_not_called()


def test_addmm_out_preserves_aliased_mat1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_ENABLE, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    bias = torch.ones(64, dtype=torch.float16, device="cpu")
    mat1 = torch.ones((32, 64), dtype=torch.float16, device="cpu")
    mat2 = torch.full((64, 64), 1 / 64, dtype=torch.float16, device="cpu")
    expected = torch.full_like(mat1, 2)

    assert addmm_out(bias, mat1, mat2, out=mat1) is mat1

    torch.testing.assert_close(mat1, expected, rtol=0, atol=0)


@pytest.mark.parametrize("operand", ["bias", "mat1", "mat2", "out"])
def test_addmm_out_respects_lazy_negative_views(
    operand: Literal["bias", "mat1", "mat2", "out"], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_ENABLE, raising=False)
    bias = torch.ones(3, device="cpu")
    mat1 = torch.ones((3, 5), device="cpu")
    mat2 = torch.full((5, 3), 0.5, device="cpu")
    out = torch.empty((3, 3), device="cpu")
    match operand:
        case "bias":
            bias = bias._neg_view()
        case "mat1":
            mat1 = mat1._neg_view()
        case "mat2":
            mat2 = mat2._neg_view()
        case "out":
            out = out._neg_view()
        case unreachable:
            assert_never(unreachable)
    expected = torch.addmm(bias, mat1, mat2)

    assert addmm_out(bias, mat1, mat2, out=out) is out

    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bad_affinity", [True, False], ids=["affinity", "library"])
def test_k3_addmm_eligible_request_requires_affinity_and_library(
    bad_affinity: bool,
    monkeypatch: pytest.MonkeyPatch,
    missing_library: str,
    load_addmm: Mock,
) -> None:
    if bad_affinity:
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    bias, mat1, mat2, _ = _inputs(_ALIGNED_SHAPE)
    reason = r"(?i)affinity|A100|aix" if bad_affinity else r"(?i)load|absent\.so"

    with pytest.raises(RuntimeError, match=reason):
        _ = addmm(bias, mat1, mat2)

    if bad_affinity:
        load_addmm.assert_not_called()
    else:
        load_addmm.assert_called_once_with(missing_library)
