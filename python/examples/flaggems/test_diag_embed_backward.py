import pytest
import torch

from .diag_embed_backward import diag_embed_backward

CASES = [
    ((64,), 0, -2, -1),
    ((32, 48), 0, -2, -1),
    ((8, 7, 33), 1, -2, -1),
    ((8, 7, 33), 1, -3, -2),
    ((8, 7, 33), -1, -2, -3),
    ((8,), 2, -2, -1),
    ((8,), -3, -2, -1),
    ((4, 6), 0, 0, 2),
]


def _reference_grad(x, grad_out, offset, dim1, dim2):
    leaf = x.detach().clone().requires_grad_(True)
    torch.diag_embed(leaf, offset=offset, dim1=dim1, dim2=dim2).backward(grad_out)
    return leaf.grad


def _output_shape(x_shape, offset, dim1, dim2):
    return torch.diag_embed(
        torch.empty(x_shape), offset=offset, dim1=dim1, dim2=dim2
    ).shape


@pytest.mark.parametrize("x_shape, offset, dim1, dim2", CASES)
def test_diag_embed_backward(x_shape, offset, dim1, dim2):
    torch.manual_seed(0)
    x = torch.randn(x_shape, dtype=torch.float32, device="cpu")
    grad_out = torch.randn(
        _output_shape(x_shape, offset, dim1, dim2),
        dtype=torch.float32,
        device="cpu",
    )

    ref = _reference_grad(x, grad_out, offset, dim1, dim2)
    tri = diag_embed_backward(grad_out, x, offset, dim1, dim2)

    assert tri.shape == x.shape
    assert tri.dtype == x.dtype
    torch.testing.assert_close(tri, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_diag_embed_backward_dtype(dtype):
    torch.manual_seed(0)
    x = torch.randn((8,), dtype=dtype, device="cpu")
    grad_out = torch.randn((8, 8), dtype=dtype, device="cpu")

    ref = _reference_grad(x, grad_out, 0, -2, -1)
    tri = diag_embed_backward(grad_out, x, 0, -2, -1)

    torch.testing.assert_close(tri, ref, rtol=1e-3, atol=1e-3)


def test_diag_embed_backward_empty():
    x = torch.randn((0,), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((0, 0), dtype=torch.float32, device="cpu")

    tri = diag_embed_backward(grad_out, x)

    assert tri.shape == (0,)


def test_diag_embed_backward_non_contiguous():
    torch.manual_seed(0)
    x = torch.randn((8,), dtype=torch.float32, device="cpu")
    base = torch.randn((8, 16), dtype=torch.float32, device="cpu")
    grad_out = base[:, :8]
    assert not grad_out.is_contiguous()

    ref = _reference_grad(x, grad_out, 0, -2, -1)
    tri = diag_embed_backward(grad_out, x, 0, -2, -1)

    torch.testing.assert_close(tri, ref, rtol=1e-6, atol=1e-6)
