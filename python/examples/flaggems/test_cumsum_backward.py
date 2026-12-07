import pytest
import torch

from .cumsum_backward import cumsum_backward

SHAPE_DIMS = [
    ((1024,), 0),
    ((128, 64), 0),
    ((128, 64), 1),
    ((128, 64), -1),
    ((16, 32, 64), 1),
    ((8, 3, 7, 5), 2),
    ((2637,), -1),
    ((64, 1025), 1),
    ((2, 2049, 3), 1),
]


def _reference_grad(x, grad_out, dim):
    leaf = x.detach().clone().double().requires_grad_(True)
    torch.cumsum(leaf, dim).backward(grad_out.double())
    return leaf.grad


@pytest.mark.parametrize("shape, dim", SHAPE_DIMS)
def test_cumsum_backward(shape, dim):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    grad_out = torch.randn(shape, dtype=torch.float32, device="cpu")

    ref = _reference_grad(x, grad_out, dim)
    tri = cumsum_backward(grad_out, x, dim)

    assert tri.shape == x.shape
    assert tri.dtype == x.dtype
    torch.testing.assert_close(tri.double(), ref, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cumsum_backward_dtype(dtype):
    torch.manual_seed(0)
    x = torch.randn((16, 32), dtype=dtype, device="cpu")
    grad_out = torch.randn((16, 32), dtype=dtype, device="cpu")

    ref = _reference_grad(x, grad_out, 1)
    tri = cumsum_backward(grad_out, x, 1)

    torch.testing.assert_close(tri.double(), ref, rtol=1e-3, atol=1e-3)


def test_cumsum_backward_dim_default():
    torch.manual_seed(0)
    x = torch.randn((4, 16), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((4, 16), dtype=torch.float32, device="cpu")

    ref = _reference_grad(x, grad_out, 1)
    tri = cumsum_backward(grad_out, x)

    torch.testing.assert_close(tri.double(), ref, rtol=1e-4, atol=1e-3)


def test_cumsum_backward_single_element_axis():
    torch.manual_seed(0)
    x = torch.randn((3, 1, 4), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((3, 1, 4), dtype=torch.float32, device="cpu")

    tri = cumsum_backward(grad_out, x, 1)

    torch.testing.assert_close(tri, grad_out, rtol=1e-6, atol=1e-6)


def test_cumsum_backward_zero_dim():
    x = torch.tensor(2.0, dtype=torch.float32, device="cpu")
    grad_out = torch.tensor(1.5, dtype=torch.float32, device="cpu")

    tri = cumsum_backward(grad_out, x)

    assert tri.ndim == 0
    assert tri.dtype == x.dtype
    torch.testing.assert_close(tri, grad_out)


def test_cumsum_backward_empty():
    x = torch.randn((0, 8), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((0, 8), dtype=torch.float32, device="cpu")

    tri = cumsum_backward(grad_out, x, 0)

    assert tri.shape == (0, 8)


def test_cumsum_backward_int_dtype_rejected():
    x = torch.zeros((4, 8), dtype=torch.int32, device="cpu")
    grad_out = torch.zeros((4, 8), dtype=torch.int32, device="cpu")
    with pytest.raises(TypeError):
        cumsum_backward(grad_out, x, 1)


def test_cumsum_backward_non_contiguous():
    torch.manual_seed(0)
    x = torch.randn((64, 32), dtype=torch.float32, device="cpu")
    grad_out = torch.randn((32, 64), dtype=torch.float32, device="cpu").t()
    assert not grad_out.is_contiguous()

    ref = _reference_grad(x, grad_out, 1)
    tri = cumsum_backward(grad_out, x, 1)

    torch.testing.assert_close(tri.double(), ref, rtol=1e-4, atol=1e-3)
