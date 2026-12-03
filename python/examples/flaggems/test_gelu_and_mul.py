import pytest
import torch

from .gelu_and_mul import gelu_and_mul

SHAPES = [(64,), (1024,), (64, 128), (2, 19, 8)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_and_mul(shape, approximate):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu", requires_grad=True)
    y = torch.randn(shape, dtype=torch.float32, device="cpu", requires_grad=True)

    ref_x = x.detach().clone().double().requires_grad_(True)
    ref_y = y.detach().clone().double().requires_grad_(True)
    ref_out = torch.mul(torch.nn.functional.gelu(ref_x, approximate=approximate), ref_y)
    res_out = gelu_and_mul(x, y, approximate)

    assert res_out.shape == x.shape
    torch.testing.assert_close(res_out, ref_out.to(torch.float32), rtol=1e-4, atol=1e-4)

    out_grad = torch.randn(shape, dtype=torch.float32, device="cpu")

    ref_x_grad, ref_y_grad = torch.autograd.grad(
        ref_out, (ref_x, ref_y), out_grad.double()
    )
    res_x_grad, res_y_grad = torch.autograd.grad(res_out, (x, y), out_grad)

    torch.testing.assert_close(
        res_x_grad, ref_x_grad.to(torch.float32), rtol=1e-3, atol=1e-4
    )
    torch.testing.assert_close(
        res_y_grad, ref_y_grad.to(torch.float32), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_and_mul_dtype(dtype, approximate):
    torch.manual_seed(0)
    x = torch.randn(1024, dtype=dtype, device="cpu")
    y = torch.randn(1024, dtype=dtype, device="cpu")

    ref = torch.mul(
        torch.nn.functional.gelu(x.double(), approximate=approximate), y.double()
    )
    tri = gelu_and_mul(x, y, approximate)

    torch.testing.assert_close(tri, ref.to(dtype), rtol=1e-3, atol=1e-3)


def test_gelu_and_mul_invalid_approximate_rejected():
    x = torch.randn(8, dtype=torch.float32, device="cpu")
    y = torch.randn(8, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError):
        gelu_and_mul(x, y, approximate="bogus")
