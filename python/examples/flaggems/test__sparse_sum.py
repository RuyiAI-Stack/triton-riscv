import pytest
import torch

from ._sparse_sum import (
    _sparse_sum,
    _sparse_sum_dim,
    _sparse_sum_dim_dtype,
    _sparse_sum_dim_out,
    _sparse_sum_dtype,
)


def _make_coo(shape, density=0.5, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, dtype=dtype, generator=g)
    mask = torch.rand(shape, generator=g) < density
    return (x * mask).to_sparse().coalesce()


@pytest.mark.parametrize("shape", [(4, 5), (8,), (3, 7, 2)])
def test__sparse_sum(shape):
    x = _make_coo(shape)

    ref = torch.ops.aten._sparse_sum(x)
    tri = _sparse_sum(x)

    assert tri.layout == torch.strided
    assert tri.shape == ref.shape
    torch.testing.assert_close(tri, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test__sparse_sum_dtype(dtype):
    x = _make_coo((4, 5))

    ref = torch.ops.aten._sparse_sum.dtype(x, dtype=dtype)
    tri = _sparse_sum_dtype(x, dtype=dtype)

    assert tri.dtype == dtype
    torch.testing.assert_close(tri, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dim", [[0], [1], [0, 1]])
def test__sparse_sum_dim(dim):
    x = _make_coo((4, 5))

    ref = torch.ops.aten._sparse_sum.dim(x, dim)
    tri = _sparse_sum_dim(x, dim)

    # summing every sparse dim collapses to a dense total; keeping any
    # sparse dim leaves a sparse COO result
    assert tri.shape == ref.shape
    if ref.layout == torch.sparse_coo:
        assert tri.layout == torch.sparse_coo
        torch.testing.assert_close(
            tri.coalesce().to_dense(), ref.coalesce().to_dense(), rtol=1e-5, atol=1e-6
        )
    else:
        assert tri.layout == ref.layout
        torch.testing.assert_close(tri, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dim", [[0], [1]])
def test__sparse_sum_dim_dtype(dim):
    x = _make_coo((4, 5))

    ref = torch.ops.aten._sparse_sum.dim_dtype(x, dim, dtype=torch.float64)
    tri = _sparse_sum_dim_dtype(x, dim, dtype=torch.float64)

    assert tri.dtype == torch.float64
    torch.testing.assert_close(
        tri.coalesce().to_dense(), ref.coalesce().to_dense(), rtol=1e-5, atol=1e-6
    )


def test__sparse_sum_dim_out_writes_out():
    x = _make_coo((4, 5))

    ref = torch.ops.aten._sparse_sum.dim(x, [1])
    out = torch.empty_like(ref)
    ret = _sparse_sum_dim_out(x, [1], out=out)

    assert ret is out
    assert out.layout == torch.sparse_coo
    assert out.shape == ref.shape
    torch.testing.assert_close(
        out.coalesce().to_dense(), ref.coalesce().to_dense(), rtol=1e-5, atol=1e-6
    )


def test__sparse_sum_dim_out_layout_mismatch_rejected():
    x = _make_coo((4, 5))
    out = torch.zeros(5, dtype=torch.float32)

    with pytest.raises(RuntimeError):
        _sparse_sum_dim_out(x, [1], out=out)
