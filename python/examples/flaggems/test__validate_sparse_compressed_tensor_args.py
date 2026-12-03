import pytest
import torch

from ._validate_sparse_compressed_tensor_args import (
    _validate_sparse_compressed_tensor_args,
)


def test_valid_csr_args_accepted():
    csr = torch.randn(2, 4).to_sparse_csr()

    _validate_sparse_compressed_tensor_args(
        csr.crow_indices(),
        csr.col_indices(),
        csr.values(),
        list(csr.shape),
        torch.sparse_csr,
    )


def test_valid_csc_args_accepted():
    csc = torch.randn(2, 4).to_sparse_csc()

    _validate_sparse_compressed_tensor_args(
        csc.ccol_indices(),
        csc.row_indices(),
        csc.values(),
        list(csc.shape),
        torch.sparse_csc,
    )


def test_csr_wrong_crow_shape_rejected():
    csr = torch.randn(2, 4).to_sparse_csr()
    crow = torch.zeros(2, dtype=torch.int64)

    with pytest.raises(RuntimeError, match="crow_indices"):
        _validate_sparse_compressed_tensor_args(
            crow, csr.col_indices(), csr.values(), list(csr.shape), torch.sparse_csr
        )


def test_csr_wrong_col_shape_rejected():
    csr = torch.randn(2, 4).to_sparse_csr()
    col = torch.zeros(csr._nnz() + 1, dtype=torch.int64)

    with pytest.raises(RuntimeError, match="col_indices"):
        _validate_sparse_compressed_tensor_args(
            csr.crow_indices(), col, csr.values(), list(csr.shape), torch.sparse_csr
        )
