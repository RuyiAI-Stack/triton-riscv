import pytest
import torch

from .matmul_bias_activation import matmul_bias_activation

MNK_SHAPES = [
    (1, 1, 32),
    (15, 160, 1024),
    (495, 5333, 71),
    (128, 256, 512),
]


@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
def test_matmul_bias_activation(M, N, K):
    torch.manual_seed(0)
    x = torch.randn(M, K, dtype=torch.float32, device="cpu")
    w = torch.randn(K, N, dtype=torch.float32, device="cpu")
    bias = torch.randn(N, dtype=torch.float32, device="cpu")

    ref = torch.relu(torch.mm(x.double(), w.double()) + bias.double())
    tri = matmul_bias_activation(x, w, bias)

    assert tri.shape == (M, N)
    torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-3, atol=1e-3)


def test_matmul_bias_activation_row_bias():
    torch.manual_seed(0)
    x = torch.randn(16, 32, dtype=torch.float32, device="cpu")
    w = torch.randn(32, 64, dtype=torch.float32, device="cpu")
    bias = torch.randn(1, 64, dtype=torch.float32, device="cpu")

    ref = torch.relu(torch.mm(x.double(), w.double()) + bias.double())
    tri = matmul_bias_activation(x, w, bias)

    torch.testing.assert_close(tri, ref.to(torch.float32), rtol=1e-3, atol=1e-3)


def test_matmul_bias_activation_bf16_large_k():
    # upstream switches to fused_mba_kernel for bf16 inputs with K >= 4096;
    # pin that branch separately from the generic fp32 path
    torch.manual_seed(0)
    x = torch.randn(15, 4096, dtype=torch.bfloat16, device="cpu")
    w = torch.randn(4096, 160, dtype=torch.bfloat16, device="cpu")
    bias = torch.randn(160, dtype=torch.bfloat16, device="cpu")

    ref = torch.relu(torch.mm(x.double(), w.double()) + bias.double())
    tri = matmul_bias_activation(x, w, bias)

    assert tri.shape == (15, 160)
    assert tri.dtype == torch.bfloat16
    torch.testing.assert_close(tri, ref.to(torch.bfloat16), rtol=1.6e-2, atol=1.6e-2)


def test_matmul_bias_activation_dim_mismatch_rejected():
    x = torch.randn(16, 32, dtype=torch.float32, device="cpu")
    w = torch.randn(64, 64, dtype=torch.float32, device="cpu")
    bias = torch.randn(64, dtype=torch.float32, device="cpu")
    with pytest.raises(AssertionError):
        matmul_bias_activation(x, w, bias)
