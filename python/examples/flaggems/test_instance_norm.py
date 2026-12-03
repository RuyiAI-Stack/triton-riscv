import pytest
import torch
import torch.nn.functional as F

from .instance_norm import instance_norm

SHAPES = [
    (2, 3, 2, 2),
    (4, 16, 8, 8),
    (2, 3, 1024),
    (2, 3, 10240),
]


def _make_inputs(shape, has_weight_bias, has_running_stats):
    B, C = shape[:2]
    inp = torch.randn(shape, dtype=torch.float32, device="cpu", requires_grad=True)
    weight = bias = None
    if has_weight_bias:
        weight = torch.randn(C, dtype=torch.float32, device="cpu", requires_grad=True)
        bias = torch.randn(C, dtype=torch.float32, device="cpu", requires_grad=True)
    running_mean = running_var = None
    if has_running_stats:
        running_mean = torch.randn(C, dtype=torch.float32, device="cpu")
        running_var = torch.randn(C, dtype=torch.float32, device="cpu").abs() + 1e-5
    return inp, weight, bias, running_mean, running_var


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("has_weight_bias", [False, True])
@pytest.mark.parametrize("use_input_stats", [True, False])
@pytest.mark.parametrize("has_running_stats", [False, True])
def test_instance_norm(shape, has_weight_bias, use_input_stats, has_running_stats):
    if not use_input_stats and not has_running_stats:
        pytest.skip("aten requires running stats when use_input_stats is False")

    torch.manual_seed(0)
    inp, weight, bias, running_mean, running_var = _make_inputs(
        shape, has_weight_bias, has_running_stats
    )
    momentum, eps = 0.1, 1e-5

    ref_mean = None if running_mean is None else running_mean.clone().double()
    ref_var = None if running_var is None else running_var.clone().double()
    ref_in = inp.detach().clone().double().requires_grad_(True)
    ref_w = None
    if weight is not None:
        ref_w = weight.detach().clone().double().requires_grad_(True)
    ref_b = None
    if bias is not None:
        ref_b = bias.detach().clone().double().requires_grad_(True)
    ref_out = F.instance_norm(
        ref_in,
        running_mean=ref_mean,
        running_var=ref_var,
        weight=ref_w,
        bias=ref_b,
        use_input_stats=use_input_stats,
        momentum=momentum,
        eps=eps,
    )

    out = instance_norm(
        inp,
        weight=weight,
        bias=bias,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=use_input_stats,
        momentum=momentum,
        eps=eps,
    )

    assert out.shape == inp.shape
    torch.testing.assert_close(out, ref_out.to(torch.float32), rtol=1e-4, atol=1e-4)
    if has_running_stats:
        torch.testing.assert_close(
            running_mean, ref_mean.to(torch.float32), rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            running_var, ref_var.to(torch.float32), rtol=1e-4, atol=1e-5
        )

    grad_out = torch.randn(shape, dtype=torch.float32, device="cpu")
    if use_input_stats:
        leafs = (inp,) if weight is None else (inp, weight, bias)
        ref_leafs = (ref_in,) if ref_w is None else (ref_in, ref_w, ref_b)
        ref_grads = torch.autograd.grad(ref_out, ref_leafs, grad_out.double())
        grads = torch.autograd.grad(out, leafs, grad_out)
        for tri, ref in zip(grads, ref_grads):
            torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_instance_norm_dtype(dtype):
    torch.manual_seed(0)
    shape = (2, 3, 64)
    C = shape[1]
    inp = torch.randn(shape, dtype=dtype, device="cpu")
    weight = torch.randn(C, dtype=dtype, device="cpu")
    bias = torch.randn(C, dtype=dtype, device="cpu")

    ref_out = F.instance_norm(
        inp.double(), weight=weight.double(), bias=bias.double(), eps=1e-5
    )
    out = instance_norm(inp, weight=weight, bias=bias, eps=1e-5)

    torch.testing.assert_close(out, ref_out.to(dtype), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("shape", [(4, 16, 8, 8), (2, 3, 1024), (2, 3, 128, 128)])
@pytest.mark.parametrize("eps", [0.1, 1.0])
def test_instance_norm_running_var_recovery(shape, eps):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    C = shape[1]
    momentum = 0.1

    ref_mean = torch.zeros(C)
    ref_var = torch.ones(C)
    F.instance_norm(
        x,
        running_mean=ref_mean,
        running_var=ref_var,
        use_input_stats=True,
        momentum=momentum,
        eps=eps,
    )

    running_mean = torch.zeros(C)
    running_var = torch.ones(C)
    instance_norm(
        x,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=True,
        momentum=momentum,
        eps=eps,
    )

    torch.testing.assert_close(running_mean, ref_mean, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(running_var, ref_var, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("shape", [(2, 3, 16), (2, 3, 64)])
def test_instance_norm_near_constant_output(shape):
    torch.manual_seed(1)
    x = (
        torch.ones(shape, dtype=torch.float32, device="cpu")
        + torch.randn(shape, dtype=torch.float32, device="cpu") * 1e-6
    )

    ref_out = F.instance_norm(x.double())
    out = instance_norm(x)

    torch.testing.assert_close(out, ref_out.to(torch.float32), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("shape", [(2, 3, 16), (2, 3, 64)])
def test_instance_norm_running_var_non_negative(shape):
    # exactly-constant channels with momentum=1.0 over a zero-initialized
    # running_var expose the raw recovered batch variance, which stays a
    # tiny negative number unless the kernel clamps it
    x = torch.ones(shape, dtype=torch.float32, device="cpu")
    C = shape[1]
    running_mean = torch.zeros(C)
    running_var = torch.zeros(C)

    instance_norm(
        x,
        running_mean=running_mean,
        running_var=running_var,
        use_input_stats=True,
        momentum=1.0,
        eps=1e-5,
    )

    assert bool(torch.all(running_var >= 0))
    torch.testing.assert_close(running_mean, torch.ones(C), rtol=1e-5, atol=1e-6)
