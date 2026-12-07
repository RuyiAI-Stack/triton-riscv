import pytest
import torch

from .matrix_H import matrix_H


@pytest.mark.parametrize("shape", [(4, 5), (7, 3), (16, 16), (0, 5), (5, 0)])
def test_matrix_h_real(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    out = matrix_H(x)
    assert out.shape == shape[::-1]
    torch.testing.assert_close(out, x.t(), rtol=0, atol=0)


def test_matrix_h_zero_copy_view():
    torch.manual_seed(0)
    x = torch.randn(4, 5, dtype=torch.float32, device="cpu")
    out = matrix_H(x)
    assert out.data_ptr() == x.data_ptr()
    assert torch._C._is_alias_of(out, x)
    out[1, 0] = 5.0
    assert x[0, 1] == 5.0


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_matrix_h_complex(dtype):
    torch.manual_seed(0)
    x = torch.randn(4, 5, dtype=dtype, device="cpu")
    out = matrix_H(x)
    assert out.shape == (5, 4)
    torch.testing.assert_close(out, x.mH, rtol=0, atol=0)
    torch.testing.assert_close(out, x.t().conj(), rtol=0, atol=0)


def test_matrix_h_strided_views():
    torch.manual_seed(0)
    x = torch.randn(8, 10, dtype=torch.float32, device="cpu")
    for view in (x.t(), x[::2, ::2], x[1:, 3:]):
        assert not view.is_contiguous()
        out = matrix_H(view)
        torch.testing.assert_close(out, view.t(), rtol=0, atol=0)
        assert torch._C._is_alias_of(out, view)


def test_matrix_h_autograd_flow():
    torch.manual_seed(0)
    xc = torch.randn(4, 5, dtype=torch.complex64, device="cpu", requires_grad=True)
    # the gradient carries the output's (transposed) shape
    grad_c = torch.randn(5, 4, dtype=torch.complex64, device="cpu")
    matrix_H(xc).backward(grad_c)
    torch.testing.assert_close(xc.grad, grad_c.mH, rtol=0, atol=0)

    xr = torch.randn(4, 5, device="cpu", requires_grad=True)
    grad_r = torch.randn(5, 4, device="cpu")
    matrix_H(xr).backward(grad_r)
    torch.testing.assert_close(xr.grad, grad_r.t(), rtol=0, atol=0)


def test_matrix_h_1d_rejected():
    x = torch.randn(6, dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError):
        matrix_H(x)
    empty = torch.randn(0, dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError):
        matrix_H(empty)


def test_matrix_h_3d_rejected():
    x = torch.randn(2, 3, 4, dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError):
        matrix_H(x)


def test_matrix_h_0d_degrades_to_conj():
    x = torch.tensor(2.0 + 3.0j)
    out = matrix_H(x)
    torch.testing.assert_close(out, x.conj(), rtol=0, atol=0)
    xr = torch.tensor(3.5)
    out_r = matrix_H(xr)
    torch.testing.assert_close(out_r, xr.conj(), rtol=0, atol=0)
