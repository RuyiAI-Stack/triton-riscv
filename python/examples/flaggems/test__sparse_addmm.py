import pytest
import torch

from ._sparse_addmm import _sparse_addmm

MNK = [
    (4, 3, 5),
    (8, 2, 16),
    (1, 1, 4),
]


@pytest.mark.parametrize("M, N, K", MNK)
@pytest.mark.parametrize("beta, alpha", [(1.0, 1.0), (2.0, 3.0), (0.0, 1.5)])
def test__sparse_addmm_coo_mat1(M, N, K, beta, alpha):
    torch.manual_seed(0)
    dense = torch.randn(M, N, dtype=torch.float32, device="cpu")
    mat1 = (torch.randn(M, K, dtype=torch.float32, device="cpu") * 1.5).to_sparse()
    mat1 = mat1.coalesce()
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")

    ref = torch.ops.aten._sparse_addmm(dense, mat1, mat2, beta=beta, alpha=alpha)
    tri = _sparse_addmm(dense, mat1, mat2, beta=beta, alpha=alpha)

    assert tri.shape == (M, N)
    assert tri.layout == torch.strided
    torch.testing.assert_close(tri, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("M, N, K", MNK)
def test__sparse_addmm_csr_mat1(M, N, K):
    torch.manual_seed(0)
    dense = torch.randn(M, N, dtype=torch.float32, device="cpu")
    mat1 = (torch.randn(M, K, dtype=torch.float32, device="cpu") * 1.5).to_sparse()
    mat1 = mat1.coalesce().to_sparse_csr()
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")

    ref = torch.ops.aten._sparse_addmm(dense, mat1, mat2, beta=1.0, alpha=2.0)
    tri = _sparse_addmm(dense, mat1, mat2, beta=1.0, alpha=2.0)

    torch.testing.assert_close(tri, ref, rtol=1e-5, atol=1e-5)


def test__sparse_addmm_dense_mat1_fallback():
    torch.manual_seed(0)
    dense = torch.randn(4, 3, dtype=torch.float32, device="cpu")
    mat1 = torch.randn(4, 5, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(5, 3, dtype=torch.float32, device="cpu")

    ref = torch.addmm(dense, mat1, mat2, beta=1.0, alpha=2.0)
    tri = _sparse_addmm(dense, mat1, mat2, beta=1.0, alpha=2.0)

    torch.testing.assert_close(tri, ref, rtol=1e-5, atol=1e-5)


def test__sparse_addmm_sparse_self_rejected():
    dense = torch.randn(4, 3).to_sparse()
    mat1 = torch.randn(4, 5).to_sparse()
    mat2 = torch.randn(5, 3)
    with pytest.raises(RuntimeError):
        _sparse_addmm(dense, mat1, mat2)
