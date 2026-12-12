import pytest
import torch

from .softmax import (
    softmax,
    softmax_backward,
    softmax_backward_out,
    softmax_out,
)


@pytest.mark.parametrize("size", [512, 1023, 1024])
def test_softmax(size):
    torch.manual_seed(0)
    x = torch.randn(size, dtype=torch.float32, device="cpu")

    ref_out = torch.softmax(x, dim=-1)
    tri_out = softmax(x, dim=-1)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size", [512, 1023, 1024])
def test_softmax_2d(size):
    torch.manual_seed(0)
    x = torch.randn(size, size, dtype=torch.float32, device="cpu")

    ref_out = torch.softmax(x, dim=-1)
    tri_out = softmax(x, dim=-1)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size", [512, 1023, 1024])
def test_softmax_backward(size):
    torch.manual_seed(0)
    x = torch.randn(size, dtype=torch.float32, device="cpu", requires_grad=True)
    grad_output = torch.randn(size, dtype=torch.float32, device="cpu")

    output = torch.softmax(x, dim=-1)
    ref_grad = torch.autograd.grad(output, x, grad_output)[0]

    tri_grad = softmax_backward(grad_output, output, dim=-1, input_dtype=x.dtype)

    torch.testing.assert_close(tri_grad, ref_grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size", [512, 1024])
def test_softmax_out(size):
    torch.manual_seed(0)
    x = torch.randn(size, dtype=torch.float32, device="cpu")
    out = torch.empty(size, dtype=torch.float32, device="cpu")

    ref_out = torch.softmax(x, dim=-1)
    tri_out = softmax_out(x, dim=-1, out=out)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size", [512, 1024])
def test_softmax_backward_out(size):
    torch.manual_seed(0)
    x = torch.randn(size, dtype=torch.float32, device="cpu", requires_grad=True)
    grad_output = torch.randn(size, dtype=torch.float32, device="cpu")

    output = torch.softmax(x, dim=-1)
    ref_grad = torch.autograd.grad(output, x, grad_output)[0]

    grad_input = torch.empty(size, dtype=torch.float32, device="cpu")
    tri_grad = softmax_backward_out(
        grad_output, output, dim=-1, input_dtype=x.dtype, grad_input=grad_input
    )

    torch.testing.assert_close(tri_grad, ref_grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grad_input, ref_grad, rtol=1e-4, atol=1e-4)


# N above 8192 exceeds the 8192 TILE_N cap, so the inner kernels must take
# their multi-tile branch (ONE_TILE_PER_CTA = TILE_N >= N). 8193 and 12289
# are one full tile plus a masked tail, 16385 is two full tiles plus a
# one-element tail, and 8191/8192 stay on the single-tile path.
LARGE_N_SIZES = [8191, 8192, 8193, 12289, 16385]


@pytest.mark.parametrize("shape,dim", [((1, 8193), -1), ((129, 2), 0)])
def test_softmax_multitile_float64(shape, dim):
    x = torch.linspace(-3.0, 7.0, shape[0] * shape[1], dtype=torch.float64).reshape(
        shape
    )
    actual = softmax(x, dim=dim)
    torch.testing.assert_close(actual, torch.softmax(x, dim=dim), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("shape,dim,tile", [((1, 8193), -1, 8192), ((129, 2), 0, 128)])
@pytest.mark.parametrize("position", ["first", "tail"])
def test_softmax_multitile_input_nan_propagates(shape, dim, tile, position):
    x = torch.zeros(shape, dtype=torch.float32)
    index = 0 if position == "first" else tile
    if dim == -1:
        x[0, index] = float("nan")
    else:
        x[index, 0] = float("nan")
    actual = softmax(x, dim=dim)
    torch.testing.assert_close(
        actual, torch.softmax(x, dim=dim), rtol=1e-4, atol=1e-4, equal_nan=True
    )


@pytest.mark.parametrize("N", LARGE_N_SIZES)
def test_softmax_large_n(N):
    torch.manual_seed(0)
    x = torch.randn(4, N, dtype=torch.float32, device="cpu")

    ref_out = torch.softmax(x, dim=-1)
    tri_out = softmax(x, dim=-1)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("N", LARGE_N_SIZES)
def test_softmax_out_large_n(N):
    torch.manual_seed(0)
    x = torch.randn(4, N, dtype=torch.float32, device="cpu")
    # Prefill with NaN so a column the kernel skips fails the comparison
    # deterministically instead of reading empty_like garbage.
    out = torch.full((4, N), float("nan"), dtype=torch.float32, device="cpu")

    ref_out = torch.softmax(x, dim=-1)
    tri_out = softmax_out(x, dim=-1, out=out)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)


def test_softmax_large_n_1d():
    torch.manual_seed(0)
    x = torch.randn(8193, dtype=torch.float32, device="cpu")

    ref_out = torch.softmax(x, dim=-1)
    tri_out = softmax(x, dim=-1)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("N", LARGE_N_SIZES)
def test_softmax_backward_large_n(N):
    torch.manual_seed(0)
    x = torch.randn(4, N, dtype=torch.float32, device="cpu", requires_grad=True)
    grad_output = torch.randn(4, N, dtype=torch.float32, device="cpu")

    output = torch.softmax(x, dim=-1)
    ref_grad = torch.autograd.grad(output, x, grad_output)[0]
    tri_grad = softmax_backward(grad_output, output, dim=-1, input_dtype=x.dtype)

    torch.testing.assert_close(tri_grad, ref_grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("N", LARGE_N_SIZES)
def test_softmax_backward_out_large_n(N):
    torch.manual_seed(0)
    x = torch.randn(4, N, dtype=torch.float32, device="cpu", requires_grad=True)
    grad_output = torch.randn(4, N, dtype=torch.float32, device="cpu")
    grad_input = torch.full((4, N), float("nan"), dtype=torch.float32, device="cpu")

    output = torch.softmax(x, dim=-1)
    ref_grad = torch.autograd.grad(output, x, grad_output)[0]
    tri_grad = softmax_backward_out(
        grad_output, output, dim=-1, input_dtype=x.dtype, grad_input=grad_input
    )

    torch.testing.assert_close(tri_grad, ref_grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(grad_input, ref_grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size", [127, 128, 129, 257])
def test_softmax_non_inner_tile_boundary(size):
    torch.manual_seed(19)
    x = torch.randn(size, 3, dtype=torch.float32)
    out = torch.full_like(x, float("nan"))

    softmax_out(x, dim=0, out=out)

    torch.testing.assert_close(out, torch.softmax(x, dim=0), rtol=1e-4, atol=1e-4)
