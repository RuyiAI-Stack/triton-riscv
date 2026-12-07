import pytest
import torch

from .sparse_csr_prod import sparse_csr_prod

DIMS = [[0], [1], [0, 1], []]


def _make_csr(shape, dtype, density=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, dtype=dtype, generator=g)
    mask = torch.rand(shape, generator=g) < density
    return (x * mask).to_sparse_csr()


def _assert_csr_close(res_out, ref_out):
    assert res_out.layout == torch.sparse_csr
    assert ref_out.layout == torch.sparse_csr
    assert res_out.shape == ref_out.shape
    assert res_out._nnz() == ref_out._nnz()
    if ref_out.values().dim() == 0:
        torch.testing.assert_close(
            res_out.values(), ref_out.values(), rtol=1e-5, atol=1e-6
        )
        return
    torch.testing.assert_close(
        res_out.to_dense(), ref_out.to_dense(), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("shape", [(64, 48), (128, 1), (1, 64)])
def test_sparse_csr_prod(dim, shape):
    sp = _make_csr(shape, torch.float32)

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, dim, True)
    res = sparse_csr_prod(sp, dim, True)

    _assert_csr_close(res, ref)


@pytest.mark.parametrize("dim", DIMS)
def test_sparse_csr_prod_ignores_unstored_zeros(dim):
    crow = torch.tensor([0, 2, 3])
    col = torch.tensor([2, 0, 1], dtype=torch.int64)
    values = torch.tensor([1.0, 2.0, 3.0])
    sp = torch.sparse_csr_tensor(crow, col, values, (2, 3))

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, dim, True)
    res = sparse_csr_prod(sp, dim, True)

    assert res._nnz() == ref._nnz()
    _assert_csr_close(res, ref)


@pytest.mark.parametrize("dim", DIMS)
def test_sparse_csr_prod_stored_zero_wins(dim):
    crow = torch.tensor([0, 2, 3])
    col = torch.tensor([0, 1, 0], dtype=torch.int64)
    values = torch.tensor([0.0, 5.0, 7.0])
    sp = torch.sparse_csr_tensor(crow, col, values, (2, 3))

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, dim, True)
    res = sparse_csr_prod(sp, dim, True)

    _assert_csr_close(res, ref)


@pytest.mark.parametrize("dim", [[0], [1]])
def test_sparse_csr_prod_empty_input(dim):
    crow = torch.tensor([0, 0, 0])
    col = torch.tensor([], dtype=torch.int64)
    values = torch.tensor([])
    sp = torch.sparse_csr_tensor(crow, col, values, (2, 3))

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, dim, True)
    res = sparse_csr_prod(sp, dim, True)

    assert res._nnz() == ref._nnz() == 0
    _assert_csr_close(res, ref)


@pytest.mark.parametrize("dim", [[0], [1]])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_sparse_csr_prod_dtype(dim, dtype):
    sp = _make_csr((32, 32), torch.float32)

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, dim, True, dtype=dtype)
    res = sparse_csr_prod(sp, dim, True, dtype=dtype)

    assert res.dtype == ref.dtype == dtype
    _assert_csr_close(res, ref)


def test_sparse_csr_prod_unsorted_columns():
    crow = torch.tensor([0, 3, 5])
    col = torch.tensor([2, 0, 1, 2, 1], dtype=torch.int64)
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    sp = torch.sparse_csr_tensor(crow, col, values, (2, 3))

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, [0], True)
    res = sparse_csr_prod(sp, [0], True)

    _assert_csr_close(res, ref)


@pytest.mark.parametrize("dim", [[0], [1]])
def test_sparse_csr_prod_empty_rows_and_columns(dim):
    crow = torch.tensor([0, 2, 2, 3, 3])
    col = torch.tensor([0, 3, 3], dtype=torch.int64)
    values = torch.tensor([2.0, 5.0, 7.0])
    sp = torch.sparse_csr_tensor(crow, col, values, (4, 5))

    ref = torch.ops.aten._sparse_csr_prod.dim_dtype(sp, dim, True)
    res = sparse_csr_prod(sp, dim, True)

    _assert_csr_close(res, ref)
    assert torch.equal(res.crow_indices(), ref.crow_indices())
    assert torch.equal(res.col_indices(), ref.col_indices())


@pytest.mark.parametrize("kwargs", [dict(dim=[1], keepdim=False), dict(dim=[2])])
def test_sparse_csr_prod_rejects_bad_request(kwargs):
    sp = _make_csr((8, 8), torch.float32)
    with pytest.raises(RuntimeError):
        sparse_csr_prod(sp, **kwargs)
