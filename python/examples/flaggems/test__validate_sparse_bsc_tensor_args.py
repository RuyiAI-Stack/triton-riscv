import pytest
import torch

from ._validate_sparse_bsc_tensor_args import _validate_sparse_bsc_tensor_args


def test_valid_bsc_args_accepted():
    bsc = torch.randn(4, 4).to_sparse().to_sparse_bsc(2)

    _validate_sparse_bsc_tensor_args(
        bsc.ccol_indices(), bsc.row_indices(), bsc.values(), list(bsc.shape)
    )


def test_bsc_wrong_ccol_shape_rejected():
    bsc = torch.randn(4, 4).to_sparse().to_sparse_bsc(2)
    ccol = torch.zeros(2, dtype=torch.int64)

    with pytest.raises(RuntimeError, match="ccol_indices"):
        _validate_sparse_bsc_tensor_args(
            ccol, bsc.row_indices(), bsc.values(), list(bsc.shape)
        )


def test_bsc_wrong_row_shape_rejected():
    bsc = torch.randn(4, 4).to_sparse().to_sparse_bsc(2)
    row = torch.zeros(bsc._nnz() + 1, dtype=torch.int64)

    with pytest.raises(RuntimeError, match="row_indices"):
        _validate_sparse_bsc_tensor_args(
            bsc.ccol_indices(), row, bsc.values(), list(bsc.shape)
        )
