import pytest
import torch

from .dswiglu import dswiglu

SHAPES = [
    (2, 19, 8),
    (128, 256),
    (20, 32, 16),
]


def _reference_grad(x, grad_out):
    leaf = x.detach().clone().requires_grad_(True)
    n = leaf.shape[-1] // 2
    out = torch.nn.functional.silu(leaf[..., :n]) * leaf[..., n:]
    out.backward(grad_out)
    return leaf.grad


@pytest.mark.parametrize("shape", SHAPES)
def test_dswiglu(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    grad_out = torch.randn(
        (*shape[:-1], shape[-1] // 2), dtype=torch.float32, device="cpu"
    )

    ref = _reference_grad(x, grad_out)
    tri = dswiglu(grad_out, x)

    assert tri.shape == x.shape
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


def test_dswiglu_odd_last_dim_rejected():
    x = torch.randn((4, 7), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((4, 3), dtype=torch.float32, device="cpu")
    with pytest.raises(AssertionError):
        dswiglu(grad_out, x)
