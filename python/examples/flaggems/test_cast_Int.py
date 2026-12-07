import pytest
import torch

from .cast_Int import cast_Int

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
def test_cast_int_matches_aten(dtype, non_blocking):
    x = _make_input(dtype)
    out = cast_Int(x, non_blocking)
    ref = torch.ops.aten._cast_Int(x, non_blocking)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert out.dtype == torch.int32


def test_cast_int_identity_same_dtype():
    x = torch.randint(-100, 100, (3, 4), dtype=torch.int32)
    assert cast_Int(x) is x


def test_cast_int_wraparound_semantics():
    # PyTorch narrows int64 by wrapping and floats through int64 truncation.
    xi = torch.tensor([-(2**40), 2**40 + 5, -1, 2**32], dtype=torch.int64)
    torch.testing.assert_close(
        cast_Int(xi), torch.ops.aten._cast_Int(xi), rtol=0, atol=0
    )
    xf = torch.tensor([-258.75, 300.5, -1.5, 65535.9], dtype=torch.float64)
    torch.testing.assert_close(
        cast_Int(xf), torch.ops.aten._cast_Int(xf), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cast_int_complex_takes_real(dtype):
    x = torch.randn(2 * 17, dtype=dtype).reshape(2, 17) * 100
    out = cast_Int(x)
    ref = torch.ops.aten._cast_Int(x)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert out.dtype == torch.int32


def test_cast_int_strided_input_both_kernels():
    xt = torch.randn(4, 6).t()
    assert not xt.is_contiguous()
    torch.testing.assert_close(
        cast_Int(xt), torch.ops.aten._cast_Int(xt), rtol=0, atol=0
    )
    xs = torch.randn(4, 8)[::2, ::2]
    assert not torch.ops.aten.is_non_overlapping_and_dense(xs)
    torch.testing.assert_close(
        cast_Int(xs), torch.ops.aten._cast_Int(xs), rtol=0, atol=0
    )


def test_cast_int_sparse_coo():
    indices = torch.tensor([[0, 1, 1], [2, 0, 2]])
    values = torch.randn(3, dtype=torch.float32) * 100
    x = torch.sparse_coo_tensor(indices, values, (2, 3), is_coalesced=False)
    out = cast_Int(x)
    ref = torch.ops.aten._cast_Int(x)
    assert out.dtype == torch.int32
    assert out.layout == torch.sparse_coo
    assert out._nnz() == ref._nnz()
    torch.testing.assert_close(out._values(), ref._values(), rtol=0, atol=0)
    torch.testing.assert_close(out._indices(), ref._indices(), rtol=0, atol=0)


def test_cast_int_sparse_empty():
    indices = torch.zeros((2, 0), dtype=torch.int64)
    values = torch.zeros((0,), dtype=torch.float32)
    x = torch.sparse_coo_tensor(indices, values, (2, 3))
    out = cast_Int(x)
    assert out._nnz() == 0
    assert out.dtype == torch.int32
