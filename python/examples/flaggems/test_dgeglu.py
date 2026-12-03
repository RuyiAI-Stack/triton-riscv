import pytest
import torch

from .dgeglu import dgeglu

SHAPES = [
    (2, 19, 8),
    (128, 256),
    (20, 32, 16),
]


def _reference_grad(x, grad_out):
    leaf = x.detach().clone().requires_grad_(True)
    n = leaf.shape[-1] // 2
    out = torch.nn.functional.gelu(leaf[..., :n], approximate="tanh") * leaf[..., n:]
    out.backward(grad_out)
    return leaf.grad


@pytest.mark.parametrize("shape", SHAPES)
def test_dgeglu(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    grad_out = torch.randn(
        (*shape[:-1], shape[-1] // 2), dtype=torch.float32, device="cpu"
    )

    ref = _reference_grad(x, grad_out)
    tri = dgeglu(grad_out, x)

    assert tri.shape == x.shape
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


def test_dgeglu_empty():
    x = torch.randn((0, 8), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((0, 4), dtype=torch.float32, device="cpu")

    tri = dgeglu(grad_out, x)

    assert tri.shape == (0, 8)
