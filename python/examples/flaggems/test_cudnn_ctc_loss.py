import pytest
import torch
import torch.nn.functional as F

from .cudnn_ctc_loss import cudnn_ctc_loss


def _make_inputs(T, N, C, S):
    torch.manual_seed(0)
    logits = torch.randn(T, N, C, dtype=torch.float32, device="cpu")
    log_probs = torch.log_softmax(logits, -1)
    targets = torch.randint(1, C, (N, S), dtype=torch.int32, device="cpu")
    input_lengths = torch.full((N,), T, dtype=torch.int32, device="cpu")
    target_lengths = torch.full((N,), S, dtype=torch.int32, device="cpu")
    return log_probs, targets, input_lengths, target_lengths


def _reference(log_probs, targets, input_lengths, target_lengths):
    lp = log_probs.detach().clone().requires_grad_(True)
    losses = F.ctc_loss(
        lp,
        targets,
        input_lengths,
        target_lengths,
        blank=0,
        reduction="none",
        zero_infinity=False,
    )
    (grads,) = torch.autograd.grad(losses.sum(), lp)
    return losses, grads


def _assert_valid_region_close(tri_grad, ref_grad, input_lengths):
    # cuDNN leaves the gradient of the padded time steps uninitialized:
    # compare only the rows t < input_lengths[b]
    for b in range(input_lengths.shape[0]):
        t = int(input_lengths[b])
        torch.testing.assert_close(
            tri_grad[:t, b], ref_grad[:t, b], rtol=1e-4, atol=1e-5
        )


@pytest.mark.parametrize("T, N, C, S", [(8, 2, 5, 3), (12, 4, 7, 5), (20, 2, 11, 8)])
def test_cudnn_ctc_loss_forward(T, N, C, S):
    log_probs, targets, input_lengths, target_lengths = _make_inputs(T, N, C, S)
    ref_losses, _ = _reference(log_probs, targets, input_lengths, target_lengths)

    losses, grad = cudnn_ctc_loss(log_probs, targets, input_lengths, target_lengths)

    assert losses.shape == (N,)
    torch.testing.assert_close(losses, ref_losses, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("T, N, C, S", [(8, 2, 5, 3), (12, 4, 7, 5)])
def test_cudnn_ctc_loss_backward(T, N, C, S):
    log_probs, targets, input_lengths, target_lengths = _make_inputs(T, N, C, S)
    _, ref_grads = _reference(log_probs, targets, input_lengths, target_lengths)

    losses, grad = cudnn_ctc_loss(log_probs, targets, input_lengths, target_lengths)

    assert grad.shape == (T, N, C)
    _assert_valid_region_close(grad, ref_grads, input_lengths)


def test_cudnn_ctc_loss_varying_lengths():
    torch.manual_seed(1)
    T, N, C = 12, 3, 7
    logits = torch.randn(T, N, C, dtype=torch.float32, device="cpu")
    log_probs = torch.log_softmax(logits, -1)
    targets = torch.tensor(
        [[1, 2, 3, 0], [4, 5, 6, 2], [1, 1, 0, 0]], dtype=torch.int32, device="cpu"
    )
    input_lengths = torch.tensor([12, 9, 6], dtype=torch.int32, device="cpu")
    target_lengths = torch.tensor([3, 4, 2], dtype=torch.int32, device="cpu")

    ref_losses, ref_grads = _reference(
        log_probs, targets, input_lengths, target_lengths
    )
    losses, grad = cudnn_ctc_loss(log_probs, targets, input_lengths, target_lengths)

    torch.testing.assert_close(losses, ref_losses, rtol=1e-4, atol=1e-4)
    _assert_valid_region_close(grad, ref_grads, input_lengths)


def test_cudnn_ctc_loss_deterministic_flag():
    log_probs, targets, input_lengths, target_lengths = _make_inputs(10, 2, 6, 3)

    losses_true, _ = cudnn_ctc_loss(
        log_probs, targets, input_lengths, target_lengths, deterministic=True
    )
    losses_false, _ = cudnn_ctc_loss(
        log_probs, targets, input_lengths, target_lengths, deterministic=False
    )

    torch.testing.assert_close(losses_true, losses_false, rtol=0, atol=0)


def test_cudnn_ctc_loss_infeasible_alignment_zeroes():
    """cuDNN contract: infeasible alignments yield zero loss and zero gradient.

    Unlike F.ctc_loss, which reports inf with zero_infinity=False, the cuDNN
    path writes exact zeros; zero_infinity is accepted for schema
    compatibility only and must not change this.
    """
    torch.manual_seed(2)
    T, N, C = 4, 2, 5
    logits = torch.randn(T, N, C, dtype=torch.float32, device="cpu")
    log_probs = torch.log_softmax(logits, -1)
    # batch 0: target length 3 exceeds input length 2 -> no valid alignment
    targets = torch.tensor(
        [[1, 2, 3, 0], [1, 2, 0, 0]], dtype=torch.int32, device="cpu"
    )
    input_lengths = torch.tensor([2, 4], dtype=torch.int32, device="cpu")
    target_lengths = torch.tensor([3, 2], dtype=torch.int32, device="cpu")

    losses, grad = cudnn_ctc_loss(log_probs, targets, input_lengths, target_lengths)

    assert torch.equal(losses[0], torch.tensor(0.0))
    assert torch.equal(grad[:2, 0], torch.zeros(2, C))

    # the feasible batch still matches the reference
    ref_loss = F.ctc_loss(
        log_probs[:, 1:2],
        targets[1:2],
        input_lengths[1:2],
        target_lengths[1:2],
        blank=0,
        reduction="none",
        zero_infinity=False,
    )
    torch.testing.assert_close(losses[1], ref_loss[0], rtol=1e-4, atol=1e-4)

    # zero_infinity must not change the zeroed contract
    losses_zi, grad_zi = cudnn_ctc_loss(
        log_probs, targets, input_lengths, target_lengths, zero_infinity=True
    )
    torch.testing.assert_close(losses_zi, losses, rtol=0, atol=0)
    torch.testing.assert_close(grad_zi[:2, 0], grad[:2, 0], rtol=0, atol=0)
    torch.testing.assert_close(grad_zi[:4, 1], grad[:4, 1], rtol=0, atol=0)
