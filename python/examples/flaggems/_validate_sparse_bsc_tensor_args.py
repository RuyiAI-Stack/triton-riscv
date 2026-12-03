"""Ported from FlagGems ``ops/_validate_sparse_bsc_tensor_args.py``.

Thin layout selector over the shared compressed-layout metadata validation
(see ``_validate_sparse_compressed_tensor_args``).
"""

import torch

from ._validate_sparse_compressed_tensor_args import _validate_metadata


def _validate_sparse_bsc_tensor_args(
    ccol_indices, row_indices, values, size, check_pinning=None
):
    return _validate_metadata(
        ccol_indices, row_indices, values, size, torch.sparse_bsc, check_pinning
    )
