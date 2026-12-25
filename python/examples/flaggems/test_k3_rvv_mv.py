import os
from pathlib import Path
from typing import Final, Literal, assert_never, get_args
from unittest.mock import Mock

import pytest
import torch

from . import _k3_rvv_mv
from .mv import mv

_ENABLE: Final = "TRITON_RISCV_K3_MV"
_LIB: Final = "TRITON_RISCV_K3_MV_LIB"


@pytest.fixture
def unavailable_helper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    path = tmp_path / "absent.so"
    monkeypatch.setenv(_ENABLE, "1")
    monkeypatch.setenv(_LIB, str(path))
    monkeypatch.setattr(_k3_rvv_mv, "is_k3_host", lambda: True)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {8}, raising=False)
    loader = Mock(side_effect=OSError(f"Cannot load {path}"))
    monkeypatch.setattr(_k3_rvv_mv, "_load_mv", loader)
    return loader


def _inputs(rows: int = 144, cols: int = 384) -> tuple[torch.Tensor, torch.Tensor]:
    row = torch.arange(rows, device="cpu")
    col = torch.arange(cols, device="cpu")
    matrix = (((3 * row[:, None] + col // 2) % 17 - 8) / 16).half()
    vec = (1 - 2 * (col % 2)).half()
    # Paired columns cancel except at the ends. At row 72 the sum is
    # 1 + 3 * 2**-12, which must round up to the next FP16 value above 1.
    matrix[:, 0] = 1 + (row - 72) / 64
    matrix[:, 1] = 0
    matrix[:, -2] = 0
    matrix[:, -1] = vec[-1] * (3 * 2**-12)
    return matrix, vec


def _reference(matrix: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    return (matrix.double() * vec.double()).sum(dim=1).to(matrix.dtype)


def test_k3_mv_native_narrows_uneven_row_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.getenv(_ENABLE) != "1" or not _k3_rvv_mv.is_k3_host():
        pytest.skip("requires explicit K3 mv opt-in on K3")

    # The 36 four-row groups give each worker either four or five groups.
    matrix, vec = _inputs(144, 384)
    expected = _reference(matrix, vec)
    loader = Mock(wraps=_k3_rvv_mv._load_mv)
    monkeypatch.setattr(_k3_rvv_mv, "_load_mv", loader)

    actual = mv(matrix, vec)

    loader.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


_FallbackCase = Literal[
    "unset",
    "disabled",
    "non-host",
    "matrix-stride",
    "vector-stride",
    "matrix-negative",
    "vector-negative",
    "small-rows",
    "row-tail",
    "column-tail",
    "grad",
    "fp32",
]


@pytest.mark.parametrize("case", get_args(_FallbackCase))
def test_k3_mv_falls_back_before_loading(
    case: _FallbackCase, monkeypatch: pytest.MonkeyPatch, unavailable_helper: Mock
) -> None:
    matrix, vec = _inputs()
    match case:
        case "unset":
            monkeypatch.delenv(_ENABLE)
        case "disabled":
            monkeypatch.setenv(_ENABLE, "0")
        case "non-host":
            monkeypatch.setattr(_k3_rvv_mv, "is_k3_host", lambda: False)
        case "matrix-stride":
            matrix = matrix.T.contiguous().T
            assert not matrix.is_contiguous()
        case "vector-stride":
            vec = torch.stack((vec, -vec), dim=1).flatten()[::2]
            assert not vec.is_contiguous()
        case "matrix-negative":
            matrix = torch._neg_view(matrix)
            assert matrix.is_neg()
        case "vector-negative":
            vec = torch._neg_view(vec)
            assert vec.is_neg()
        case "small-rows":
            matrix = matrix[:112]
        case "row-tail":
            matrix, vec = _inputs(rows=145)
        case "column-tail":
            matrix, vec = _inputs(cols=386)
        case "grad":
            vec = vec.requires_grad_()
        case "fp32":
            matrix, vec = matrix.float(), vec.float()
        case unreachable:
            assert_never(unreachable)
    expected = _reference(matrix, vec)

    actual = mv(matrix, vec)

    unavailable_helper.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


_ErrorCase = Literal["mixed-affinity", "missing-library-setting", "absent-library"]


@pytest.mark.parametrize("case", get_args(_ErrorCase))
def test_k3_mv_eligible_opt_in_requires_a100_affinity_and_library(
    case: _ErrorCase, monkeypatch: pytest.MonkeyPatch, unavailable_helper: Mock
) -> None:
    match case:
        case "mixed-affinity":
            monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 8})
            reason = r"(?i)affinity|A100|aix"
        case "missing-library-setting":
            monkeypatch.delenv(_LIB)
            reason = _LIB
        case "absent-library":
            reason = r"(?i)load|absent\.so"
        case unreachable:
            assert_never(unreachable)
    matrix, vec = _inputs()

    with pytest.raises(RuntimeError, match=reason):
        _ = mv(matrix, vec)

    if case == "absent-library":
        unavailable_helper.assert_called_once()
    else:
        unavailable_helper.assert_not_called()
