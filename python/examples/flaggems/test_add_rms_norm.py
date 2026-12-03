import pytest
import torch

from .add_rms_norm import add_rms_norm

SHAPES = [
    (2, 8),
    (16, 64),
    (128, 256),
    (2, 4, 128),
    (4, 8192),
]


def _reference(x1, x2, weight, eps):
    x = x1.double() + x2.double()
    variance = x.pow(2).mean(-1, keepdim=True)
    hidden_states = x * torch.rsqrt(variance + eps)
    return weight.double() * hidden_states


@pytest.mark.parametrize("shape", SHAPES)
def test_add_rms_norm(shape):
    torch.manual_seed(0)
    n = shape[-1]
    x1 = torch.randn(shape, dtype=torch.float32, device="cpu")
    x2 = torch.randn(shape, dtype=torch.float32, device="cpu")
    weight = torch.randn(n, dtype=torch.float32, device="cpu")
    eps = 1e-5

    ref = _reference(x1, x2, weight, eps)
    tri = add_rms_norm(x1, x2, [n], weight, eps)

    assert tri.shape == x1.shape
    torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_add_rms_norm_dtype(dtype):
    torch.manual_seed(0)
    x1 = torch.randn((16, 64), dtype=dtype, device="cpu")
    x2 = torch.randn((16, 64), dtype=dtype, device="cpu")
    weight = torch.randn(64, dtype=dtype, device="cpu")

    ref = _reference(x1, x2, weight, 1e-5)
    tri = add_rms_norm(x1, x2, [64], weight, 1e-5)

    torch.testing.assert_close(tri, ref.to(dtype), rtol=1e-3, atol=1e-3)


def test_add_rms_norm_shape_mismatch_rejected():
    x1 = torch.randn(4, 8, dtype=torch.float32, device="cpu")
    x2 = torch.randn(4, 16, dtype=torch.float32, device="cpu")
    weight = torch.randn(8, dtype=torch.float32, device="cpu")
    with pytest.raises(AssertionError):
        add_rms_norm(x1, x2, [8], weight)
