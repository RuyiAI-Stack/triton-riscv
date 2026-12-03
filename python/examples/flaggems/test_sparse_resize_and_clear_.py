import pytest
import torch

from .sparse_resize_and_clear_ import sparse_resize_and_clear_

CLEAR_CASES = [
    ((4, 5), 2, 0),
    ((2, 3), 2, 0),
    ((4, 5), 1, 1),
    ((4, 5, 6), 2, 1),
]

EMPTY_CASES = [
    ((2, 3), 2, 0),
    ((4, 5), 1, 1),
    ((6, 7, 8), 2, 1),
    ((5,), 1, 0),
]


def _reference(inp, size, sparse_dim, dense_dim):
    return torch.ops.aten.sparse_resize_and_clear_.default(
        inp, size, sparse_dim, dense_dim
    )


def _assert_same_empty_state(res, ref):
    assert res.shape == ref.shape
    assert res.layout == ref.layout == torch.sparse_coo
    assert res.sparse_dim() == ref.sparse_dim()
    assert res.dense_dim() == ref.dense_dim()
    assert res._nnz() == ref._nnz() == 0
    assert res.is_coalesced() == ref.is_coalesced()
    assert res.dtype == ref.dtype
    assert tuple(res._indices().shape) == tuple(ref._indices().shape)
    assert tuple(res._values().shape) == tuple(ref._values().shape)
    assert res._indices().numel() == 0
    assert res._values().numel() == 0


@pytest.mark.parametrize("size,sparse_dim,dense_dim", CLEAR_CASES)
def test_sparse_resize_and_clear_nonempty(size, sparse_dim, dense_dim):
    torch.manual_seed(0)
    inp = torch.randn(2, 3).to_sparse()
    ref_inp = inp.clone()

    ref_out = _reference(ref_inp, size, sparse_dim, dense_dim)
    res_out = sparse_resize_and_clear_(inp, size, sparse_dim, dense_dim)

    assert ref_out is ref_inp
    assert res_out is inp, "in-place op must return the same object"
    _assert_same_empty_state(res_out, ref_out)


@pytest.mark.parametrize("size,sparse_dim,dense_dim", EMPTY_CASES)
def test_sparse_resize_and_clear_empty(size, sparse_dim, dense_dim):
    inp = torch.sparse_coo_tensor(size=(2, 3), dtype=torch.float32)
    ref_inp = inp.clone()

    ref_out = _reference(ref_inp, size, sparse_dim, dense_dim)
    res_out = sparse_resize_and_clear_(inp, size, sparse_dim, dense_dim)

    assert res_out is inp
    _assert_same_empty_state(res_out, ref_out)


def test_sparse_resize_and_clear_hybrid_input():
    torch.manual_seed(0)
    inp = torch.randn(2, 3, 4).to_sparse(2)
    assert (inp.sparse_dim(), inp.dense_dim()) == (2, 1)
    ref_inp = inp.clone()

    ref_out = _reference(ref_inp, (4, 5, 6), 2, 1)
    res_out = sparse_resize_and_clear_(inp, (4, 5, 6), 2, 1)

    assert res_out is inp
    _assert_same_empty_state(res_out, ref_out)


def test_sparse_resize_and_clear_dim_mismatch_rejected():
    x = torch.randn(4, 4).to_sparse()
    with pytest.raises(RuntimeError, match="sparse_dim"):
        sparse_resize_and_clear_(x, (4, 4, 4), 1, 1)


def test_sparse_resize_and_clear_csr_rejected():
    crow = torch.tensor([0, 1, 2])
    col = torch.tensor([0, 1])
    values = torch.randn(2)
    x = torch.sparse_csr_tensor(crow, col, values, (2, 2))
    with pytest.raises(NotImplementedError):
        sparse_resize_and_clear_(x, (3, 3), 2, 0)


def test_sparse_resize_and_clear_leaf_grad_rejected():
    values = torch.randn(3, requires_grad=True)
    indices = torch.tensor([[0, 1, 1], [2, 0, 2]])
    x = torch.sparse_coo_tensor(indices, values, (2, 3))
    with pytest.raises(RuntimeError):
        sparse_resize_and_clear_(x, (4, 5), 2, 0)
