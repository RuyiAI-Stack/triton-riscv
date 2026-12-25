import pytest
import torch

from .mv import mv


@pytest.mark.parametrize(
    "M, N",
    [(512, 512), (256, 1023), (128, 1024), (1024, 512)],
)
def test_mv(M, N):
    torch.manual_seed(0)
    a = torch.randn(M, N, device="cpu", dtype=torch.float32)
    v = torch.randn(N, device="cpu", dtype=torch.float32)

    ref = torch.mv(a, v)
    tri = mv(a, v)

    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "shape, steps",
    [
        pytest.param((4096, 1024), (1, 1), id="aligned"),
        pytest.param((240, 640), (1, 1), id="aligned_non_benchmark"),
        pytest.param((129, 256), (1, 1), id="row_tail_only"),
        pytest.param((128, 257), (1, 1), id="reduction_tail_only"),
        pytest.param((129, 257), (1, 1), id="row_and_reduction_tail"),
        pytest.param((4096, 1024), (2, 1), id="strided_matrix"),
        pytest.param((4096, 1024), (1, 2), id="strided_vector"),
    ],
)
def test_mv_fp16_row_reduction(shape: tuple[int, int], steps: tuple[int, int]) -> None:
    rows, cols = shape
    matrix_step, vector_step = steps
    row_ids = torch.arange(rows, device="cpu")[:, None]
    matrix_cols = torch.arange(cols * matrix_step, device="cpu")
    vector_cols = torch.arange(cols * vector_step, device="cpu")
    a = (((3 * row_ids + matrix_cols) % 17 - 6) / 16).to(torch.float16)[
        :, ::matrix_step
    ]
    v = ((vector_cols % 7 - 2) / 8).to(torch.float16)[::vector_step]
    assert a.is_contiguous() == (matrix_step == 1)
    assert v.is_contiguous() == (vector_step == 1)

    # Make the last column contribute to every row and distinguish the last row.
    a[:, -1] = 2
    a[-1, -1] = 6
    v[-1] = 1.5
    ref = (a.to(torch.float64) * v.to(torch.float64)).sum(dim=1)

    tri = mv(a, v)

    assert tri.shape == (rows,)
    assert tri.dtype == torch.float16
    torch.testing.assert_close(tri.to(torch.float64), ref, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("negate_matrix", [True, False], ids=["matrix", "vector"])
def test_mv_fp16_lazy_negative_view(negate_matrix: bool) -> None:
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu", dtype=torch.float16)
    v = torch.tensor([1.0, 2.0], device="cpu", dtype=torch.float16)
    if negate_matrix:
        a = torch._neg_view(a)
    else:
        v = torch._neg_view(v)
    assert a.is_neg() == negate_matrix
    assert v.is_neg() == (not negate_matrix)
    ref = torch.tensor([-5.0, -11.0], device="cpu", dtype=torch.float16)

    tri = mv(a, v)

    torch.testing.assert_close(tri, ref, rtol=0, atol=0)
