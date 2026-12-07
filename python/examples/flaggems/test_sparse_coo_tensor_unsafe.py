import pytest
import torch

from .sparse_coo_tensor_unsafe import sparse_coo_tensor_unsafe


def _make_components(nnz, dtype, seed=0, hybrid=False, unsafe_indices=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if unsafe_indices:
        indices = torch.tensor([[0, 1, 1, 5], [0, 3, 3, 1]], dtype=torch.int64)
    elif nnz == 4:
        indices = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64)
    else:
        rows = torch.randint(0, 4, (nnz,), generator=g).to(torch.int64)
        cols = torch.randint(0, 4, (nnz,), generator=g).to(torch.int64)
        indices = torch.stack([rows, cols])
    if hybrid:
        values = torch.randn((nnz, 3), dtype=dtype, generator=g)
        size = (4, 4, 3)
    else:
        values = torch.randn((nnz,), dtype=dtype, generator=g)
        size = (4, 4)
    return indices, values, size


def _assert_sparse_equal(res, ref):
    assert res.layout == torch.sparse_coo
    assert ref.layout == torch.sparse_coo
    assert res.shape == ref.shape
    torch.testing.assert_close(res._indices(), ref._indices(), rtol=0, atol=0)
    torch.testing.assert_close(res._values(), ref._values(), rtol=0, atol=0)


@pytest.mark.parametrize("nnz", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_coo_tensor_unsafe(nnz, dtype):
    indices, values, size = _make_components(nnz, dtype)

    ref = torch.ops.aten._sparse_coo_tensor_unsafe(
        indices, values, size, device=values.device
    )
    res = sparse_coo_tensor_unsafe(indices, values, size)

    _assert_sparse_equal(res, ref)
    assert res._values().data_ptr() == values.data_ptr()


@pytest.mark.parametrize("nnz", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_coo_tensor_unsafe_hybrid(nnz, dtype):
    indices, values, size = _make_components(nnz, dtype, hybrid=True)

    ref = torch.ops.aten._sparse_coo_tensor_unsafe(
        indices, values, size, device=values.device
    )
    res = sparse_coo_tensor_unsafe(indices, values, size)

    _assert_sparse_equal(res, ref)


def test_sparse_coo_tensor_unsafe_skips_index_validation():
    indices, values, size = _make_components(4, torch.float32, unsafe_indices=True)

    ref = torch.ops.aten._sparse_coo_tensor_unsafe(
        indices, values, size, dtype=torch.float64, device=values.device
    )
    res = sparse_coo_tensor_unsafe(indices, values, size, dtype=torch.float64)

    _assert_sparse_equal(res, ref)
    # the native unsafe constructor ignores a dtype that differs from the payload
    assert res.dtype == values.dtype


def test_sparse_coo_tensor_unsafe_uncoalesced_flag():
    indices = torch.tensor([[0, 0], [0, 0]], dtype=torch.int64)
    values = torch.randn(2)

    ref = torch.ops.aten._sparse_coo_tensor_unsafe(
        indices, values, (4, 4), device=values.device
    )
    res = sparse_coo_tensor_unsafe(indices, values, (4, 4))

    assert res.is_coalesced() is False
    assert ref.is_coalesced() is False
    _assert_sparse_equal(res, ref)
