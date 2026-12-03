import pytest
import torch

from .rwkv_mm_sparsity import rwkv_mm_sparsity


@pytest.mark.parametrize("n, cols", [(512, 64), (1024, 128), (2048, 32)])
def test_rwkv_mm_sparsity(n, cols):
    torch.manual_seed(0)
    k = torch.relu(torch.randn(n, dtype=torch.float32, device="cpu"))
    v = torch.randn(n, cols, dtype=torch.float32, device="cpu")

    ref = torch.matmul(k.double(), v.double())
    tri = rwkv_mm_sparsity(k, v)

    assert tri.shape == (cols,)
    torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-4, atol=1e-3)


def test_rwkv_mm_sparsity_all_zero_k():
    torch.manual_seed(0)
    k = torch.zeros(64, dtype=torch.float32, device="cpu")
    v = torch.randn(64, 16, dtype=torch.float32, device="cpu")

    tri = rwkv_mm_sparsity(k, v)

    torch.testing.assert_close(tri, torch.zeros(16), rtol=1e-6, atol=1e-6)


def test_rwkv_mm_sparsity_2d_k_rejected():
    k = torch.randn(8, 4, dtype=torch.float32, device="cpu")
    v = torch.randn(8, 16, dtype=torch.float32, device="cpu")
    with pytest.raises(AssertionError):
        rwkv_mm_sparsity(k, v)


def test_rwkv_mm_sparsity_size_mismatch_rejected():
    k = torch.randn(8, dtype=torch.float32, device="cpu")
    v = torch.randn(16, 4, dtype=torch.float32, device="cpu")
    with pytest.raises(AssertionError):
        rwkv_mm_sparsity(k, v)
