import pytest
import torch

from .addmm import addmm, addmm_dtype, addmm_dtype_out, addmm_out


def _small_addmm_reference(
    bias: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    # K3 CPU torch.addmm and @ can return incorrect values for odd tails.
    product = (mat1.double()[:, :, None] * mat2.double()[None, :, :]).sum(dim=1)
    return alpha * product + beta * bias.double()


@pytest.mark.parametrize("M, N, K", [(16, 16, 16), (32, 64, 32), (33, 65, 33)])
@pytest.mark.parametrize("alpha, beta", [(1.0, 1.0), (0.5, 2.0)])
def test_addmm(M, N, K, alpha, beta):
    torch.manual_seed(0)
    bias = torch.randn(N, dtype=torch.float32, device="cpu")
    mat1 = torch.randn(M, K, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")

    ref_out = _small_addmm_reference(bias, mat1, mat2, alpha=alpha, beta=beta).to(
        torch.float32
    )
    tri_out = addmm(bias, mat1, mat2, alpha=alpha, beta=beta)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("M, N, K", [(16, 16, 16)])
@pytest.mark.parametrize("alpha, beta", [(1.0, 1.0)])
def test_addmm_out(M, N, K, alpha, beta):
    torch.manual_seed(0)
    bias = torch.randn((M, N), dtype=torch.float32, device="cpu")
    mat1 = torch.randn(M, K, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")
    out = torch.empty((M, N), dtype=torch.float32, device="cpu")

    ref_out = torch.addmm(bias, mat1, mat2, alpha=alpha, beta=beta)
    addmm_out(bias, mat1, mat2, alpha=alpha, beta=beta, out=out)

    torch.testing.assert_close(out, ref_out, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("M, N, K", [(16, 16, 16)])
@pytest.mark.parametrize("alpha, beta", [(1.0, 1.0)])
def test_addmm_dtype_default(M, N, K, alpha, beta):
    torch.manual_seed(0)
    bias = torch.randn(N, dtype=torch.float32, device="cpu")
    mat1 = torch.randn(M, K, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")

    ref_out = torch.addmm(bias, mat1, mat2, alpha=alpha, beta=beta)
    tri_out = addmm_dtype(bias, mat1, mat2, torch.float32, alpha=alpha, beta=beta)

    torch.testing.assert_close(tri_out, ref_out, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("M, N, K", [(16, 16, 16)])
@pytest.mark.parametrize("alpha, beta", [(1.0, 1.0)])
def test_addmm_dtype_out(M, N, K, alpha, beta):
    torch.manual_seed(0)
    bias = torch.randn(N, dtype=torch.float32, device="cpu")
    mat1 = torch.randn(M, K, dtype=torch.float32, device="cpu")
    mat2 = torch.randn(K, N, dtype=torch.float32, device="cpu")
    out = torch.empty((M, N), dtype=torch.float32, device="cpu")

    ref_out = torch.addmm(bias, mat1, mat2, alpha=alpha, beta=beta)
    addmm_dtype_out(bias, mat1, mat2, torch.float32, alpha=alpha, beta=beta, out=out)

    torch.testing.assert_close(out, ref_out, rtol=1e-3, atol=1e-3)


def test_addmm_fp16_full_tiles_adds_bias_before_narrowing() -> None:
    m, n, k = 128, 256, 256
    mat1 = (torch.arange(m * k, device="cpu") % 13 - 6).reshape(m, k).half() / 16
    mat2 = (torch.arange(k * n, device="cpu") % 11 - 5).reshape(k, n).half() / 16
    bias = (torch.arange(n, device="cpu") % 7 - 3).half() / 16
    # At [0, 0], (1 + 2**-12) - 1 must retain the nonzero residual.
    # Rounding the matrix product to FP16 before adding bias would give zero.
    mat1[0] = 1
    mat2[:, 0] = 0
    mat2[0, 0] = 1
    mat2[-1, 0] = 2**-12
    bias[0] = -1
    ref_out = (mat1.float() @ mat2.float() + bias.float()).half()

    out = addmm(bias, mat1, mat2)

    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)


@pytest.mark.parametrize(
    "out_dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"]
)
def test_addmm_fp16_all_tails_writes_scaled_strided_out(out_dtype: torch.dtype) -> None:
    m, n, k = 33, 35, 37
    mat1 = (torch.arange(m * k, device="cpu") % 7 + 1).reshape(m, k).half() / 4
    mat2 = (torch.arange(k * n, device="cpu") % 11 + 1).reshape(k, n).half() / 8
    bias = 2**-6 + (torch.arange(n, device="cpu") % 5 + 1).half() * 2**-12
    alpha, beta = 0.5, 2.0
    sentinel = -7.0
    storage = torch.full((m + 2, 2 * n + 2), sentinel, dtype=out_dtype, device="cpu")
    out = storage[1:-1, 1:-1:2]
    assert not out.is_contiguous()
    ref_storage = torch.full_like(storage, sentinel)
    ref_out = _small_addmm_reference(bias, mat1, mat2, alpha=alpha, beta=beta)
    ref_storage[1:-1, 1:-1:2] = ref_out.to(out_dtype)

    result = addmm_dtype_out(
        bias, mat1, mat2, out_dtype, alpha=alpha, beta=beta, out=out
    )

    assert result is out
    torch.testing.assert_close(storage, ref_storage, rtol=0, atol=0)


@pytest.mark.parametrize(
    "input_dtype, out_dtype",
    [
        pytest.param(torch.float16, torch.float16, id="fp16"),
        pytest.param(torch.float16, torch.float32, id="fp16_to_fp32"),
        pytest.param(torch.float32, torch.float32, id="fp32"),
    ],
)
def test_addmm_beta_zero_ignores_nonfinite_bias(
    input_dtype: torch.dtype, out_dtype: torch.dtype
) -> None:
    bias = torch.tensor(
        [float("nan"), float("inf"), -float("inf")], dtype=input_dtype, device="cpu"
    )
    mat1 = torch.ones((3, 5), dtype=input_dtype, device="cpu")
    mat2 = torch.full((5, 3), 0.5, dtype=input_dtype, device="cpu")
    ref_out = torch.full((3, 3), 2.5, dtype=out_dtype, device="cpu")

    if input_dtype == out_dtype:
        out = addmm(bias, mat1, mat2, beta=0)
    else:
        out = addmm_dtype(bias, mat1, mat2, out_dtype, beta=0)

    assert out.dtype == out_dtype
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
