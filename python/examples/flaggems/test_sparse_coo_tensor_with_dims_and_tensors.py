import pytest
import torch

from .sparse_coo_tensor_with_dims_and_tensors import (
    sparse_coo_tensor_with_dims_and_tensors,
)


def _payload(size, sparse_dim, dtype, nnz=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(nnz, dtype=torch.int64)
    indices = torch.stack([base % max(int(size[d]), 1) for d in range(sparse_dim)])
    dense_shape = tuple(size[sparse_dim:])
    values = torch.randn((nnz, *dense_shape), dtype=dtype, generator=g).contiguous()
    return indices, values


def _native(
    sparse_dim, dense_dim, size, indices, values, dtype=None, is_coalesced=None
):
    return torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors(
        sparse_dim,
        dense_dim,
        size,
        indices,
        values,
        dtype=dtype,
        layout=torch.sparse_coo,
        device=indices.device,
        is_coalesced=is_coalesced,
    )


def _assert_coo_equal(res, ref):
    assert res.layout == torch.sparse_coo
    assert res.shape == ref.shape
    assert res.sparse_dim() == ref.sparse_dim()
    assert res.dense_dim() == ref.dense_dim()
    assert res.dtype == ref.dtype
    assert res._nnz() == ref._nnz()
    torch.testing.assert_close(
        res.coalesce().to_dense(), ref.coalesce().to_dense(), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize(
    "sparse_dim, dense_dim, size",
    [
        (2, 0, [4, 4]),
        (1, 0, [8]),
        (3, 0, [2, 3, 4]),
        (2, 1, [4, 4, 7]),
        (1, 2, [5, 2, 3]),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_coo_tensor_with_dims_and_tensors(sparse_dim, dense_dim, size, dtype):
    indices, values = _payload(size, sparse_dim, dtype)

    ref = _native(sparse_dim, dense_dim, size, indices, values, dtype)
    res = sparse_coo_tensor_with_dims_and_tensors(
        sparse_dim,
        dense_dim,
        size,
        indices,
        values,
        dtype=dtype,
        layout=torch.sparse_coo,
    )

    _assert_coo_equal(res, ref)


@pytest.mark.parametrize("nnz", [0, 1, 5])
def test_sparse_coo_tensor_with_dims_and_tensors_nnz(nnz):
    indices, values = _payload([4, 4], 2, torch.float32, nnz=nnz)

    ref = _native(2, 0, [4, 4], indices, values, torch.float32)
    res = sparse_coo_tensor_with_dims_and_tensors(
        2, 0, [4, 4], indices, values, dtype=torch.float32
    )

    assert res._nnz() == ref._nnz() == nnz
    _assert_coo_equal(res, ref)


def test_sparse_coo_tensor_with_dims_and_tensors_aliases_payload():
    indices, values = _payload([4, 4], 2, torch.float32)
    res = sparse_coo_tensor_with_dims_and_tensors(
        2, 0, [4, 4], indices, values, is_coalesced=True
    )

    assert res.is_coalesced()
    assert res.indices().data_ptr() == indices.data_ptr()
    assert res.values().data_ptr() == values.data_ptr()


def test_sparse_coo_tensor_with_dims_and_tensors_default_uncoalesced():
    indices, values = _payload([4, 4], 2, torch.float32)
    res = sparse_coo_tensor_with_dims_and_tensors(2, 0, [4, 4], indices, values)
    ref = _native(2, 0, [4, 4], indices, values)

    assert res.is_coalesced() is False
    assert ref.is_coalesced() is False


@pytest.mark.parametrize("is_coalesced", [True, False])
def test_sparse_coo_tensor_with_dims_and_tensors_forwards_coalesced(is_coalesced):
    indices, values = _payload([4, 4], 2, torch.float32)
    res = sparse_coo_tensor_with_dims_and_tensors(
        2, 0, [4, 4], indices, values, is_coalesced=is_coalesced
    )

    assert res.is_coalesced() is is_coalesced


def test_sparse_coo_tensor_with_dims_and_tensors_rejects_bad_layout():
    indices, values = _payload([4, 4], 2, torch.float32)
    with pytest.raises(RuntimeError):
        sparse_coo_tensor_with_dims_and_tensors(
            2, 0, [4, 4], indices, values, layout=torch.sparse_csr
        )
