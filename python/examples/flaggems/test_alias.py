import pytest
import torch

from .alias import alias, alias_backward


@pytest.mark.parametrize("shape", [(), (0,), (4096,), (31, 47), (17, 29, 5)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_alias_backward(shape, dtype):
    torch.manual_seed(0)
    grad = torch.randn(shape, dtype=dtype, device="cpu")
    tri = alias_backward(grad)
    torch.testing.assert_close(tri, grad, rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["transpose", "sliced"])
def test_alias_backward_non_contiguous(layout):
    torch.manual_seed(0)
    grad = torch.randn((34, 58), dtype=torch.float32, device="cpu")
    grad = grad.T if layout == "transpose" else grad[::2, ::2]
    assert not grad.is_contiguous()
    tri = alias_backward(grad)
    torch.testing.assert_close(tri, grad, rtol=0, atol=0)


def test_alias_view_semantics():
    torch.manual_seed(0)
    x = torch.randn(4, 5, device="cpu")
    out = alias(x)
    torch.testing.assert_close(out, x)
    assert out.data_ptr() == x.data_ptr()
    assert torch._C._is_alias_of(out, x)


def test_alias_no_grad_distinct_object():
    torch.manual_seed(0)
    x = torch.randn(4, 5, device="cpu")
    with torch.no_grad():
        out = alias(x)
    assert out is not x
    assert out.data_ptr() == x.data_ptr()


def test_alias_autograd_flow():
    torch.manual_seed(0)
    x = torch.randn(4, 5, device="cpu", requires_grad=True)
    grad = torch.randn(4, 5, device="cpu")
    out = alias(x)
    out.backward(grad)
    torch.testing.assert_close(x.grad, grad, rtol=0, atol=0)
