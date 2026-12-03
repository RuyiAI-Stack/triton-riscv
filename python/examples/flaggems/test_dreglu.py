import pytest
import torch

from .dreglu import dreglu

SHAPES = [
    (2, 19, 8),
    (128, 256),
    (20, 32, 16),
]


def _reference_grad(x, grad_out):
    leaf = x.detach().clone().requires_grad_(True)
    n = leaf.shape[-1] // 2
    out = torch.clamp(leaf[..., :n], min=0.0) * leaf[..., n:]
    out.backward(grad_out)
    return leaf.grad


@pytest.mark.parametrize("shape", SHAPES)
def test_dreglu(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    grad_out = torch.randn(
        (*shape[:-1], shape[-1] // 2), dtype=torch.float32, device="cpu"
    )

    ref = _reference_grad(x, grad_out)
    tri = dreglu(grad_out, x)

    assert tri.shape == x.shape
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


def test_dreglu_shape_mismatch_rejected():
    x = torch.randn((8, 16), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((8, 9), dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError):
        dreglu(grad_out, x)
