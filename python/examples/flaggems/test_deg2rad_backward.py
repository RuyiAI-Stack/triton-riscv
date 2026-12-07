import math

import pytest
import torch

from .deg2rad_backward import deg2rad_backward

SCALE = math.pi / 180.0


def _reference(grad):
    return grad.to(torch.float64) * SCALE


@pytest.mark.parametrize("shape", [(16,), (1023,), (64, 128), (3, 5, 7)])
def test_deg2rad_backward(shape):
    torch.manual_seed(0)
    grad = torch.randn(shape, dtype=torch.float32, device="cpu")

    ref = _reference(grad)
    tri = deg2rad_backward(grad)

    assert tri.shape == grad.shape
    assert tri.dtype == grad.dtype
    torch.testing.assert_close(tri.double(), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_deg2rad_backward_dtype(dtype):
    torch.manual_seed(0)
    grad = torch.randn((1024,), dtype=dtype, device="cpu")

    ref = _reference(grad)
    tri = deg2rad_backward(grad)

    torch.testing.assert_close(tri.double(), ref, rtol=1e-3, atol=1e-3)


def test_deg2rad_backward_empty():
    grad = torch.randn((0,), dtype=torch.float32, device="cpu")

    tri = deg2rad_backward(grad)

    assert tri.shape == (0,)


def test_deg2rad_backward_large():
    torch.manual_seed(0)
    grad = torch.randn((20000,), dtype=torch.float32, device="cpu")

    ref = _reference(grad)
    tri = deg2rad_backward(grad)

    torch.testing.assert_close(tri.double(), ref, rtol=1e-4, atol=1e-4)


def test_deg2rad_backward_non_contiguous():
    torch.manual_seed(0)
    grad = torch.randn((64, 128), dtype=torch.float32, device="cpu").t()
    assert not grad.is_contiguous()

    ref = _reference(grad)
    tri = deg2rad_backward(grad)

    torch.testing.assert_close(tri.double(), ref, rtol=1e-4, atol=1e-4)
