import pytest
import torch

from .convolution_overrideable_backward import convolution_overrideable_backward

CONFIGS = [
    ((2, 16, 10, 10), (16, 16, 3, 3), (1, 1), (1, 1), (1, 1), False, 1),
    ((2, 16, 12, 12), (16, 8, 3, 3), (2, 2), (2, 2), (2, 2), False, 2),
    ((2, 16, 9, 9), (8, 16, 3, 3), (1, 2), (1, 1), (1, 2), False, 1),
    ((2, 16, 11), (16, 16, 3), (1,), (1,), (1,), False, 1),
    ((2, 16, 12), (16, 8, 3), (2,), (1,), (2,), False, 2),
    ((2, 16, 6, 6, 6), (16, 16, 3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), False, 1),
    ((2, 16, 8, 8), (16, 16, 3, 3), (2, 1), (1, 1), (1, 1), True, 1),
    ((2, 16, 8, 8), (16, 8, 3, 3), (1, 1), (2, 0), (2, 1), True, 2),
    ((2, 16, 8), (16, 16, 3), (2,), (1,), (1,), True, 1),
    ((2, 16, 5, 5, 5), (16, 16, 3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), True, 1),
]


def _forward(x, w, stride, padding, dilation, transposed, groups):
    output_padding = (0,) * (w.dim() - 2)
    return torch.ops.aten.convolution(
        x,
        w,
        None,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
    )


def _reference_grad_input(
    x, w, grad_out, stride, padding, dilation, transposed, groups
):
    leaf = x.detach().clone().requires_grad_(True)
    _forward(leaf, w, stride, padding, dilation, transposed, groups).backward(grad_out)
    return leaf.grad


@pytest.mark.parametrize(
    "x_shape, w_shape, stride, padding, dilation, transposed, groups", CONFIGS
)
def test_convolution_overrideable_backward(
    x_shape, w_shape, stride, padding, dilation, transposed, groups
):
    torch.manual_seed(0)
    x = torch.randn(x_shape, dtype=torch.float32, device="cpu")
    w = torch.randn(w_shape, dtype=torch.float32, device="cpu")
    out = _forward(x, w, stride, padding, dilation, transposed, groups)
    grad_out = torch.randn(out.shape, dtype=torch.float32, device="cpu")

    ref = _reference_grad_input(
        x, w, grad_out, stride, padding, dilation, transposed, groups
    )
    output_padding = (0,) * (w.dim() - 2)
    tri = convolution_overrideable_backward(
        grad_out, x, w, stride, padding, dilation, transposed, output_padding, groups
    )

    assert tri.shape == x.shape
    assert tri.dtype == x.dtype
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


def test_convolution_overrideable_backward_non_contiguous():
    torch.manual_seed(0)
    x = torch.randn((2, 16, 10, 10), dtype=torch.float32, device="cpu")
    w = torch.randn((16, 16, 3, 3), dtype=torch.float32, device="cpu")
    out = _forward(x, w, (1, 1), (1, 1), (1, 1), False, 1)
    base = torch.randn(
        (out.shape[0], out.shape[1], out.shape[2], out.shape[3] * 2),
        dtype=torch.float32,
        device="cpu",
    )
    grad_out = base[..., : out.shape[3]]
    assert not grad_out.is_contiguous()

    ref = _reference_grad_input(x, w, grad_out, (1, 1), (1, 1), (1, 1), False, 1)
    tri = convolution_overrideable_backward(
        grad_out, x, w, (1, 1), (1, 1), (1, 1), False, (0, 0), 1
    )

    assert tri.shape == x.shape
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)
