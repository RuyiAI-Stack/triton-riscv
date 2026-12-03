import pytest
import torch

from .cast_Half import cast_Half

DTYPES = [
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
]


def _make_input(dtype):
    if dtype is torch.bool:
        return (torch.arange(2 * 17) % 3 == 0).reshape(2, 17)
    elif dtype.is_floating_point:
        return torch.randn(2 * 17, dtype=dtype).reshape(2, 17) * 100
    else:
        info = torch.iinfo(dtype)
        lo = max(info.min, -70000)
        hi = min(info.max, 70001)
        return torch.randint(lo, hi, (2, 17), dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_cast_half_matches_aten(dtype, non_blocking):
    x = _make_input(dtype)
    out = cast_Half(x, non_blocking)
    ref = torch.ops.aten._cast_Half(x, non_blocking)
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)
    assert out.dtype == torch.float16


def test_cast_half_identity_same_dtype():
    x = torch.randn(3, 4, dtype=torch.float16)
    assert cast_Half(x) is x


def test_cast_half_special_values():
    x = torch.tensor(
        [float("inf"), float("-inf"), float("nan"), 1e30, 1e-40],
        dtype=torch.float32,
    )
    out = cast_Half(x)
    ref = torch.ops.aten._cast_Half(x)
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cast_half_complex_takes_real(dtype):
    x = torch.randn(2 * 17, dtype=dtype).reshape(2, 17) * 100
    out = cast_Half(x)
    ref = torch.ops.aten._cast_Half(x)
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)
    assert out.dtype == torch.float16


def test_cast_half_strided_input_both_kernels():
    xt = torch.randn(4, 6).t()
    assert not xt.is_contiguous()
    torch.testing.assert_close(
        cast_Half(xt), torch.ops.aten._cast_Half(xt), rtol=0, atol=0
    )
    xs = torch.randn(4, 8)[::2, ::2]
    assert not torch.ops.aten.is_non_overlapping_and_dense(xs)
    torch.testing.assert_close(
        cast_Half(xs), torch.ops.aten._cast_Half(xs), rtol=0, atol=0
    )
