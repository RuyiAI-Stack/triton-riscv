import pytest
import torch

from .matmuladd import matmuladd

MNK_SHAPES = [
    (1, 1, 32),
    (15, 160, 1024),
    (495, 5333, 71),
]


@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
def test_matmuladd_vector_bias(M, N, K):
    torch.manual_seed(0)
    mat1 = torch.randn(M, K, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")
    bias = torch.randn(N, dtype=torch.float32, device="cpu")

    ref = torch.matmul(mat1.double(), mat2.double()) + bias.double()
    tri = matmuladd(mat1, mat2, bias)

    assert tri.shape == (M, N)
    torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
def test_matmuladd_matrix_bias(M, N, K):
    torch.manual_seed(0)
    mat1 = torch.randn(M, K, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")
    bias = torch.randn(M, N, dtype=torch.float32, device="cpu")

    ref = torch.matmul(mat1.double(), mat2.double()) + bias.double()
    tri = matmuladd(mat1, mat2, bias)

    assert tri.shape == (M, N)
    torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-3, atol=1e-3)
