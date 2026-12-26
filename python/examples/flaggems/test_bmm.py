import pytest
import torch

from .bmm import bmm, bmm_out


@pytest.mark.parametrize("batch", [2, 4])
@pytest.mark.parametrize("M, N, K", [(128, 64, 64), (32, 16, 32)])
def test_bmm_forward(batch, M, N, K):
    torch.manual_seed(0)
    A = torch.randn(batch, M, K, dtype=torch.float32, device="cpu")
    B = torch.randn(batch, K, N, dtype=torch.float32, device="cpu")
    ref = torch.bmm(A, B)
    tri = bmm(A, B)
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("batch", [2])
@pytest.mark.parametrize("M, N, K", [(128, 64, 64)])
def test_bmm_out(batch, M, N, K):
    torch.manual_seed(0)
    A = torch.randn(batch, M, K, dtype=torch.float32, device="cpu")
    B = torch.randn(batch, K, N, dtype=torch.float32, device="cpu")
    out = torch.empty(batch, M, N, dtype=torch.float32, device="cpu")
    ref = torch.bmm(A, B)
    bmm_out(A, B, out)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def _assert_fp16_bmm(actual: torch.Tensor, ref: torch.Tensor) -> None:
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual.double(), ref, rtol=1e-3, atol=1e-4)


def _scaled_normal(shape: tuple[int, int, int], rng: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=rng, dtype=torch.float16, device="cpu") / 16


def _bmm_multiply_reduce(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # The K3 BLAS returned incorrect values at ragged edges.
    return (a.double()[:, :, :, None] * b.double()[:, None, :, :]).sum(dim=2)


@pytest.mark.parametrize(
    "shape, use_blas",
    [
        pytest.param((8, 256, 256, 256), True, id="aligned"),
        pytest.param((2, 32, 16, 32), False, id="small"),
        pytest.param((2, 129, 65, 33), False, id="all_tails"),
    ],
)
def test_bmm_fp16(shape: tuple[int, int, int, int], use_blas: bool) -> None:
    batch, m, n, k = shape
    rng = torch.Generator().manual_seed(0)
    a = _scaled_normal((batch, m, k), rng)
    b = _scaled_normal((batch, k, n), rng)
    ref = torch.bmm(a.double(), b.double()) if use_blas else _bmm_multiply_reduce(a, b)

    _assert_fp16_bmm(bmm(a, b), ref)


def test_bmm_out_fp16_all_tails_strided() -> None:
    batch, m, n, k = 2, 19, 23, 65
    rng = torch.Generator().manual_seed(0)
    a_storage = _scaled_normal((2 * batch, m, 2 * k + 2), rng)
    b_storage = _scaled_normal((2 * batch, n, 2 * k + 2), rng)
    a = a_storage[1::2, :, 1:-1:2]
    b = b_storage[::2, :, 1:-1:2].transpose(1, 2)
    ref = _bmm_multiply_reduce(a, b)

    sentinel = -7.0
    storage = torch.full(
        (2 * batch + 1, m + 2, 2 * n + 2), sentinel, dtype=torch.float16, device="cpu"
    )
    out = storage[1::2, 1:-1, 1:-1:2]
    outside = torch.ones_like(storage, dtype=torch.bool)
    outside[1::2, 1:-1, 1:-1:2] = False
    assert not a.is_contiguous() and not b.is_contiguous() and not out.is_contiguous()

    assert bmm_out(a, b, out) is out

    _assert_fp16_bmm(storage[~outside].reshape(ref.shape), ref)
    assert torch.all(storage[outside] == sentinel)


@pytest.mark.parametrize("use_out", [False, True], ids=["bmm", "bmm_out"])
def test_bmm_fp16_accumulation_preserves_cancellation_residual(use_out: bool) -> None:
    a = torch.ones((2, 3, 256), dtype=torch.float16, device="cpu")
    a[1] = -1
    b = torch.zeros((2, 256, 5), dtype=torch.float16, device="cpu")
    residual = 2**-12
    # The small term is lost if the partial sum 1 + 2**-12 is rounded to FP16.
    b[:, 0, :] = 1
    b[:, 1, :] = residual
    b[:, -1, :] = -1
    ref = torch.full((2, 3, 5), residual, dtype=torch.float64, device="cpu")
    ref[1] = -residual

    if use_out:
        out = torch.empty(ref.shape, dtype=torch.float16, device="cpu")
        assert bmm_out(a, b, out) is out
    else:
        out = bmm(a, b)

    _assert_fp16_bmm(out, ref)
