import pytest
import torch

from .grouped_gemm_w8a8 import grouped_gemm_w8a8


def _make_case(lengths, n, k, seed=20261019):
    torch.manual_seed(seed)
    m, e = sum(lengths), len(lengths)
    A = torch.randint(-128, 128, (m, k), dtype=torch.int8)
    B = torch.randint(-128, 128, (e, n, k), dtype=torch.int8)
    As = 0.005 + 0.01 * torch.rand((m, 1))
    Bs = 0.005 + 0.01 * torch.rand((e, n, 1))
    C = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
    rows = torch.tensor(lengths, dtype=torch.int32)
    indices = torch.repeat_interleave(
        torch.arange(e, dtype=torch.int32), rows, output_size=m
    )
    return A, As, B, Bs, C, indices, rows


def _reference(A, As, B, Bs, lengths):
    output = torch.empty((A.shape[0], B.shape[1]), dtype=torch.bfloat16)
    start = 0
    for expert, count in enumerate(lengths):
        end = start + count
        dot = A[start:end].double() @ B[expert].double().T
        output[start:end] = (
            dot * As[start:end].double() * Bs[expert, :, 0].double()
        ).bfloat16()
        start = end
    return output


def _assert_case(args, lengths):
    expected = _reference(*args[:4], lengths)
    actual = args[4]
    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    if expected.numel() == 0:
        return
    rms = expected.float().square().mean().sqrt().clamp_min(1e-6)
    torch.testing.assert_close(
        actual.float() / rms, expected.float() / rms, rtol=0.016, atol=1e-3
    )


@pytest.mark.parametrize(
    "lengths, n, k",
    [
        ([4, 8, 4], 64, 256),
        ([1, 0, 1], 32, 6144),
        ([16], 128, 128),
        ([2, 0, 3, 0, 1], 48, 512),
        ([0, 1, 3, 0, 7], 65, 129),
        ([0, 0, 0], 64, 128),
        ([0, 1, 0], 0, 128),
        ([0, 1, 0], 17, 0),
    ],
)
def test_grouped_gemm_w8a8(lengths, n, k):
    args = _make_case(lengths, n, k)

    assert grouped_gemm_w8a8(*args) is None

    _assert_case(args, lengths)
