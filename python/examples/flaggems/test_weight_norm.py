import pytest
import torch

from .weight_norm import weight_norm

SHAPES = [
    (1, 2),
    (4096, 256),
    (4, 256, 3),
]


def _make_inputs(shape, dim, dtype):
    v = torch.randn(shape, dtype=dtype, device="cpu", requires_grad=True)
    g_shape = [1 if i != dim else shape[i] for i in range(v.ndim)]
    g = torch.randn(g_shape, dtype=dtype, device="cpu", requires_grad=True)
    return v, g


def _reference_grads(v, g, dim, grad_out):
    ref_v = v.detach().clone().double().requires_grad_(True)
    ref_g = g.detach().clone().double().requires_grad_(True)
    ref_out = torch._weight_norm(ref_v, ref_g, dim)
    ref_gv, ref_gg = torch.autograd.grad(ref_out, (ref_v, ref_g), grad_out.double())
    return ref_out, ref_gv, ref_gg


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_weight_norm(shape, dim):
    torch.manual_seed(0)
    dim = dim % len(shape)
    v, g = _make_inputs(shape, dim, torch.float32)
    grad_out = torch.randn(shape, dtype=torch.float32, device="cpu")

    ref_out, ref_gv, ref_gg = _reference_grads(v, g, dim, grad_out)
    out = weight_norm(v, g, dim)
    gv, gg = torch.autograd.grad(out, (v, g), grad_out)

    assert out.shape == v.shape
    torch.testing.assert_close(out, ref_out.to(torch.float32), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        gv, ref_gv.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )
    torch.testing.assert_close(
        gg, ref_gg.to(torch.float32), rtol=1e-4, atol=1e-4, equal_nan=True
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("dim", [0, -1])
def test_weight_norm_dtype(dtype, dim):
    torch.manual_seed(0)
    shape = (64, 128)
    dim = dim % len(shape)
    v, g = _make_inputs(shape, dim, dtype)
    grad_out = torch.randn(shape, dtype=dtype, device="cpu")

    ref_out, ref_gv, ref_gg = _reference_grads(v, g, dim, grad_out)
    out = weight_norm(v, g, dim)
    gv, gg = torch.autograd.grad(out, (v, g), grad_out)

    torch.testing.assert_close(out, ref_out.to(dtype), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        gv, ref_gv.to(dtype), rtol=1e-3, atol=1e-3, equal_nan=True
    )
    torch.testing.assert_close(
        gg, ref_gg.to(dtype), rtol=1e-3, atol=1e-3, equal_nan=True
    )
