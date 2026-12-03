import pytest
import torch

from .sparse_csr_tensor_unsafe import sparse_csr_tensor_unsafe


def _make_components(nnz, dtype, seed=0, hybrid=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    crow = torch.tensor([0, 1, 2, 3, 4][: nnz + 1], dtype=torch.int64)
    if nnz == 4:
        col = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    else:
        col = torch.randint(0, 4, (nnz,), generator=g).to(torch.int64)
    shape = (nnz, 2) if hybrid else (nnz,)
    values = torch.randn(shape, dtype=dtype, generator=g)
    return crow, col, values


def _assert_sparse_equal(res, ref):
    assert res.layout == torch.sparse_csr
    assert ref.layout == torch.sparse_csr
    assert res.shape == ref.shape
    torch.testing.assert_close(res.crow_indices(), ref.crow_indices(), rtol=0, atol=0)
    torch.testing.assert_close(res.col_indices(), ref.col_indices(), rtol=0, atol=0)
    torch.testing.assert_close(res.values(), ref.values(), rtol=0, atol=0)


@pytest.mark.parametrize("nnz", [0, 1, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_csr_tensor_unsafe(nnz, dtype):
    crow, col, values = _make_components(nnz, dtype)
    size = (4, 4)

    ref = torch.ops.aten._sparse_csr_tensor_unsafe(
        crow, col, values, size, dtype=values.dtype, device=values.device
    )
    res = sparse_csr_tensor_unsafe(crow, col, values, size)

    _assert_sparse_equal(res, ref)
    # without a dtype request the payload aliases the input values storage
    if nnz > 0:
        assert res.values().data_ptr() == values.data_ptr()


@pytest.mark.parametrize("nnz", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sparse_csr_tensor_unsafe_hybrid(nnz, dtype):
    crow, col, values = _make_components(nnz, dtype, hybrid=True)
    size = (4, 4, 2)

    ref = torch.ops.aten._sparse_csr_tensor_unsafe(
        crow, col, values, size, dtype=values.dtype, device=values.device
    )
    res = sparse_csr_tensor_unsafe(crow, col, values, size)

    _assert_sparse_equal(res, ref)


@pytest.mark.parametrize("nnz", [1, 4])
def test_sparse_csr_tensor_unsafe_dtype_conversion(nnz):
    crow, col, values = _make_components(nnz, torch.float32)
    size = (4, 4)
    target = torch.float64

    ref_values = values.to(target)
    ref = torch.ops.aten._sparse_csr_tensor_unsafe(
        crow, col, ref_values, size, dtype=target, device=values.device
    )
    res = sparse_csr_tensor_unsafe(crow, col, values, size, dtype=target)

    _assert_sparse_equal(res, ref)
    assert res.values().dtype == target


def test_sparse_csr_tensor_unsafe_skips_index_validation():
    # crow not non-decreasing, a col index outside the column range
    crow = torch.tensor([0, 3, 1], dtype=torch.int64)
    col = torch.tensor([7, 0], dtype=torch.int64)
    values = torch.randn(2)
    size = (4, 4)

    ref = torch.ops.aten._sparse_csr_tensor_unsafe(
        crow, col, values, size, dtype=values.dtype, device=values.device
    )
    res = sparse_csr_tensor_unsafe(crow, col, values, size)

    _assert_sparse_equal(res, ref)
