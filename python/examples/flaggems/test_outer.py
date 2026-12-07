import pytest
import torch

from .outer import outer

MN_SHAPES = [
    (1, 32),
    (160, 1024),
    (5333, 497),
]


def _reference_grads(x, y, grad_out):
    rx = x.detach().clone().double().requires_grad_(True)
    ry = y.detach().clone().double().requires_grad_(True)
    out = torch.outer(rx, ry)
    gx, gy = torch.autograd.grad(out, (rx, ry), grad_out.double())
    return out, gx, gy


@pytest.mark.parametrize("M, N", MN_SHAPES)
def test_outer(M, N):
    torch.manual_seed(0)
    x = torch.randn(M, dtype=torch.float32, device="cpu", requires_grad=True)
    y = torch.randn(N, dtype=torch.float32, device="cpu", requires_grad=True)
    grad_out = torch.randn(M, N, dtype=torch.float32, device="cpu")

    ref_out, ref_gx, ref_gy = _reference_grads(x, y, grad_out)
    out = outer(x, y)
    gx, gy = torch.autograd.grad(out, (x, y), grad_out)

    assert out.shape == (M, N)
    torch.testing.assert_close(out, ref_out.to(torch.float32), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gx, ref_gx.to(torch.float32), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gy, ref_gy.to(torch.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_outer_dtype(dtype):
    torch.manual_seed(0)
    x = torch.randn(64, dtype=dtype, device="cpu", requires_grad=True)
    y = torch.randn(128, dtype=dtype, device="cpu", requires_grad=True)
    grad_out = torch.randn(64, 128, dtype=dtype, device="cpu")

    ref_out, ref_gx, ref_gy = _reference_grads(x, y, grad_out)
    out = outer(x, y)
    gx, gy = torch.autograd.grad(out, (x, y), grad_out)

    torch.testing.assert_close(out, ref_out.to(dtype), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(gx, ref_gx.to(dtype), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(gy, ref_gy.to(dtype), rtol=1e-3, atol=1e-3)


def test_outer_rejects_2d_input():
    x = torch.randn(2, 3)
    y = torch.randn(3)
    with pytest.raises(AssertionError):
        outer(x, y)
