import pytest
import torch

from .reglu import reglu

SHAPES = [
    (2,),
    (2, 19, 8),
    (128, 256),
    (20, 32, 16),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 30),
]


def _reference(x):
    n = x.shape[-1] // 2
    a = x[..., :n]
    b = x[..., n:]
    return torch.clamp(a, min=0.0) * b


@pytest.mark.parametrize("shape", SHAPES)
def test_reglu(shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32, device="cpu")

    ref = _reference(x)
    tri = reglu(x)

    assert tri.shape == (*shape[:-1], shape[-1] // 2)
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_reglu_dtype(dtype):
    torch.manual_seed(0)
    x = torch.randn((64, 128), dtype=dtype, device="cpu")

    ref = _reference(x)
    tri = reglu(x)

    assert tri.dtype == x.dtype
    torch.testing.assert_close(tri, ref, rtol=1e-3, atol=1e-3)


def test_reglu_non_contiguous():
    torch.manual_seed(0)
    x = torch.randn((128, 256), dtype=torch.float32, device="cpu").t()
    assert not x.is_contiguous()

    ref = _reference(x)
    tri = reglu(x)

    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


def test_reglu_empty():
    x = torch.randn((0, 8), dtype=torch.float32, device="cpu")

    ref = _reference(x)
    tri = reglu(x)

    assert tri.shape == (0, 4)
    torch.testing.assert_close(tri, ref)


def test_reglu_odd_last_dim_rejected():
    x = torch.randn((4, 7), dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError):
        reglu(x)


def test_reglu_zero_dim_rejected():
    x = torch.tensor(3.0, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError):
        reglu(x)
