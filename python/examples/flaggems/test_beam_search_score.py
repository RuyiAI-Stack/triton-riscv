import pytest
import torch

from .beam_search_score import beam_search_score, beam_search_score_

SHAPES = [(4, 32), (8, 128), (16, 1024)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_beam_search_score(shape, dtype):
    torch.manual_seed(0)
    log_probs = torch.randn(shape, dtype=dtype, device="cpu")
    beam_scores = torch.randn(shape[0], dtype=dtype, device="cpu")

    ref = log_probs + beam_scores.unsqueeze(-1)
    tri = beam_search_score(log_probs, beam_scores)

    assert tri.shape == log_probs.shape
    torch.testing.assert_close(tri, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_beam_search_score_inplace(shape, dtype):
    torch.manual_seed(0)
    log_probs = torch.randn(shape, dtype=dtype, device="cpu")
    beam_scores = torch.randn(shape[0], dtype=dtype, device="cpu")
    ref = log_probs.clone() + beam_scores.unsqueeze(-1)

    out = beam_search_score_(log_probs, beam_scores)
    assert out is log_probs

    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(log_probs, ref, rtol=1e-4, atol=1e-4)
