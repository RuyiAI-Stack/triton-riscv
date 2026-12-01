import importlib

import pytest
import torch

from ._prelu_kernel_backward import _prelu_kernel_backward


def _aten(grad, x, w):
    return torch.ops.aten._prelu_kernel_backward(grad, x, w)


def _check(grad, x, w_flat, w_aten):
    ref_gi, ref_contrib = _aten(grad, x, w_aten)
    gi, contrib = _prelu_kernel_backward(grad, x, w_flat)
    assert gi.shape == ref_gi.shape
    assert contrib.shape == ref_contrib.shape
    torch.testing.assert_close(gi, ref_gi, rtol=0.0, atol=0.0)
    torch.testing.assert_close(contrib, ref_contrib, rtol=0.0, atol=0.0)


def test_prelu_kernel_backward_matches_aten_low_level():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4, 4)
    w = torch.randn(3)
    grad = torch.randn(2, 3, 4, 4)
    _check(grad, x, w, w.reshape(1, 3, 1, 1))


def test_prelu_kernel_backward_zero_input_uses_weight():
    x = torch.tensor([0.0, 1.0, -1.0, 2.0])
    grad = torch.ones(4)
    w = torch.tensor([0.25])
    _check(grad, x, w, w)
    gi, contrib = _prelu_kernel_backward(grad, x, w)
    torch.testing.assert_close(gi, torch.tensor([0.25, 1.0, 0.25, 1.0]))
    torch.testing.assert_close(contrib, torch.tensor([0.0, 0.0, -1.0, 0.0]))


def test_prelu_kernel_backward_scalar_weight_and_1d():
    torch.manual_seed(0)
    x = torch.randn(5)
    grad = torch.randn(5)
    w = torch.tensor([0.25])
    _check(grad, x, w, w)
    x2 = torch.randn(2, 3, 8)
    grad2 = torch.randn(2, 3, 8)
    _check(grad2, x2, w, w)


def test_prelu_kernel_backward_contrib_is_per_element():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 4)
    w = torch.randn(3)
    grad = torch.randn(2, 3, 4)
    _, contrib = _prelu_kernel_backward(grad, x, w)
    assert contrib.shape == x.shape
    expected = torch.where(x < 0, grad * x, torch.zeros_like(x))
    torch.testing.assert_close(contrib, expected, rtol=0.0, atol=0.0)


def test_prelu_kernel_backward_missing_args():
    with pytest.raises(ValueError):
        _prelu_kernel_backward(torch.randn(3))


def test_prelu_kernel_backward_triton_path(monkeypatch):
    mod = importlib.import_module("flaggems._prelu_kernel_backward")
    launches = []
    real_run = mod._prelu_backward_kernel.run

    def spy_run(*args, **kwargs):
        launches.append(kwargs.get("grid"))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(mod._prelu_backward_kernel, "run", spy_run)
    x = torch.randn(2, 3, 4, 4)
    w = torch.randn(3)
    grad = torch.randn(2, 3, 4, 4)
    gi, contrib = mod._prelu_kernel_backward(grad, x, w)
    assert len(launches) >= 1, "_prelu_kernel_backward must launch the Triton kernel"
    ref_gi, ref_contrib = _aten(grad, x, w.reshape(1, 3, 1, 1))
    torch.testing.assert_close(gi, ref_gi, rtol=0.0, atol=0.0)
    torch.testing.assert_close(contrib, ref_contrib, rtol=0.0, atol=0.0)


def test_prelu_kernel_backward_empty():
    x = torch.empty(0, 3, 4, 4)
    w = torch.randn(3)
    grad = torch.empty(0, 3, 4, 4)
    gi, contrib = _prelu_kernel_backward(grad, x, w)
    assert gi.shape == (0, 3, 4, 4)
    assert contrib.shape == (0, 3, 4, 4)
