import pytest
import torch

from .diagonal_scatter_backward import diagonal_scatter_backward

CASES = [
    ((32, 48), 0, 0, 1),
    ((32, 48), 1, 0, 1),
    ((32, 48), -2, 0, 1),
    ((16, 8, 7), 0, 1, 2),
    ((16, 8, 7), 2, 1, 2),
    ((16, 8, 7), 0, 2, 1),
    ((4, 3, 5, 6), -1, 1, 3),
    ((4, 3, 5, 6), 0, 3, 0),
]


def _reference_grads(input, src, grad_out, offset, dim1, dim2):
    inp = input.detach().clone().requires_grad_(True)
    s = src.detach().clone().requires_grad_(True)
    torch.diagonal_scatter(inp, s, offset, dim1, dim2).backward(grad_out)
    return inp.grad, s.grad


def _src_shape(input_shape, offset, dim1, dim2):
    return torch.diagonal(torch.empty(input_shape), offset, dim1, dim2).shape


@pytest.mark.parametrize("input_shape, offset, dim1, dim2", CASES)
def test_diagonal_scatter_backward(input_shape, offset, dim1, dim2):
    torch.manual_seed(0)
    inp = torch.randn(input_shape, dtype=torch.float32, device="cpu")
    src = torch.randn(
        _src_shape(input_shape, offset, dim1, dim2),
        dtype=torch.float32,
        device="cpu",
    )
    out = torch.diagonal_scatter(inp, src, offset, dim1, dim2)
    grad_out = torch.randn(out.shape, dtype=torch.float32, device="cpu")

    ref_input, ref_src = _reference_grads(inp, src, grad_out, offset, dim1, dim2)
    tri_input, tri_src = diagonal_scatter_backward(grad_out, src, offset, dim1, dim2)

    assert tri_input.shape == inp.shape
    assert tri_src.shape == ref_src.shape
    torch.testing.assert_close(tri_input, ref_input, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(tri_src, ref_src, rtol=1e-6, atol=1e-6)


def test_diagonal_scatter_backward_same_dims_rejected():
    grad_out = torch.randn((4, 4), dtype=torch.float32, device="cpu")
    src = torch.randn((4,), dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError):
        diagonal_scatter_backward(grad_out, src, 0, 1, 1)


def test_diagonal_scatter_backward_empty_diagonal():
    torch.manual_seed(0)
    grad_out = torch.randn((4, 4), dtype=torch.float32, device="cpu")
    src = torch.randn((0,), dtype=torch.float32, device="cpu")

    tri_input, tri_src = diagonal_scatter_backward(grad_out, src, 6, 0, 1)

    assert tri_src.shape == (0,)
    torch.testing.assert_close(tri_input, grad_out, rtol=1e-6, atol=1e-6)


def test_diagonal_scatter_backward_empty_grad():
    grad_out = torch.randn((0, 5), dtype=torch.float32, device="cpu")
    src = torch.randn((0,), dtype=torch.float32, device="cpu")

    tri_input, tri_src = diagonal_scatter_backward(grad_out, src, 0, 0, 1)

    assert tri_input.shape == (0, 5)
    assert tri_src.shape == (0,)


def test_diagonal_scatter_backward_non_contiguous():
    torch.manual_seed(0)
    inp = torch.randn((8, 8), dtype=torch.float32, device="cpu")
    src = torch.randn((8,), dtype=torch.float32, device="cpu")
    base = torch.randn((8, 16), dtype=torch.float32, device="cpu")
    grad_out = base[:, :8]
    assert not grad_out.is_contiguous()

    ref_input, ref_src = _reference_grads(inp, src, grad_out, 0, 0, 1)
    tri_input, tri_src = diagonal_scatter_backward(grad_out, src, 0, 0, 1)

    torch.testing.assert_close(tri_input, ref_input, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(tri_src, ref_src, rtol=1e-6, atol=1e-6)
