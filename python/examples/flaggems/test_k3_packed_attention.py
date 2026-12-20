import os
from pathlib import Path

import numpy as np
import pytest
import torch

from ._k3_packed_attention import is_k3_host
from .attention import (
    scaled_dot_product_attention,
    scaled_dot_product_attention_forward,
)


def _inputs(length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(37)
    q = torch.randn((1, 8, 1, 128), generator=rng, dtype=torch.float16)
    k = torch.randn((1, 8, length, 128), generator=rng, dtype=torch.float16)
    v = torch.randn(k.shape, generator=rng, dtype=torch.float16) + 0.25
    return q, k, v


@pytest.mark.parametrize("length", [4096, 4095, 17, 1])
def test_packed_decode_matches_fp64(length: int) -> None:
    if os.getenv("TRITON_RISCV_K3_PACKED_ATTENTION") != "1":
        pytest.skip("requires explicit K3 packed attention opt-in and aix")
    assert is_k3_host()
    q, k, v = _inputs(length)
    q64, k64, v64 = (t.numpy().astype(np.float64) for t in (q, k, v))
    scores = np.einsum("bhqd,bhkd->bhqk", q64, k64) / (128**0.5)
    maximum = scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores - maximum)
    total = weights.sum(axis=-1, keepdims=True)
    expected = np.einsum("bhqk,bhkd->bhqd", weights / total, v64)
    expected_log2_lse = (maximum * np.log2(np.e) + np.log2(total)).squeeze(-1)

    actual, log2_lse = scaled_dot_product_attention_forward(q, k, v)

    assert actual.shape == q.shape and actual.dtype == torch.float16
    assert log2_lse.shape == q.shape[:-1] and log2_lse.dtype == torch.float32
    np.testing.assert_allclose(actual.numpy(), expected, atol=2e-6, rtol=6e-4)
    np.testing.assert_allclose(
        log2_lse.numpy(), expected_log2_lse, atol=1e-5, rtol=1e-6
    )


def test_packed_decode_missing_helper_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if os.getenv("TRITON_RISCV_K3_PACKED_ATTENTION") != "1":
        pytest.skip("requires explicit K3 packed attention opt-in and aix")
    assert is_k3_host()
    monkeypatch.setenv(
        "TRITON_RISCV_K3_PACKED_ATTENTION_LIB", str(tmp_path / "absent.so")
    )

    with pytest.raises(
        RuntimeError, match="Cannot load the K3 packed IME attention helper"
    ):
        scaled_dot_product_attention(*_inputs(17))


@pytest.mark.parametrize(
    "case", ["disabled", "scale", "causal", "layout", "dtype", "grad", "non_k3"]
)
def test_packed_decode_outside_contract_uses_triton(
    case: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if case == "non_k3" and is_k3_host():
        pytest.skip("non-K3 control")
    q, k, v = _inputs(17)
    if case == "layout":
        k = k.transpose(-1, -2).contiguous().transpose(-1, -2)
    if case == "dtype":
        q, k, v = q.float(), k.float(), v.float()
    if case == "grad":
        q.requires_grad_()
    scale = 0.125 if case == "scale" else None
    causal = case == "causal"
    with monkeypatch.context() as baseline:
        baseline.delenv("TRITON_RISCV_K3_PACKED_ATTENTION", raising=False)
        expected = scaled_dot_product_attention(q, k, v, scale=scale, is_causal=causal)

    monkeypatch.setenv(
        "TRITON_RISCV_K3_PACKED_ATTENTION_LIB", str(tmp_path / "absent.so")
    )
    monkeypatch.setenv(
        "TRITON_RISCV_K3_PACKED_ATTENTION", "0" if case == "disabled" else "1"
    )
    actual = scaled_dot_product_attention(q, k, v, scale=scale, is_causal=causal)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.requires_grad == expected.requires_grad
