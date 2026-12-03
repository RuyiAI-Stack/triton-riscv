import pytest
import torch

from ._sparse_mm_reduce_impl_backward import _sparse_mm_reduce_impl_backward


def _make_csr(shape, density=0.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32, generator=g)
    mask = torch.rand(shape, generator=g) < density
    return (x * mask).to_sparse_csr()


def _aten_backward(sp, grad_out, w, reduce, mask=(True, True)):
    fwd = torch.ops.aten._sparse_mm_reduce_impl(sp, w, reduce)
    arg_out = fwd[1] if isinstance(fwd, tuple) else torch.empty(0, dtype=torch.int64)
    return torch.ops.aten._sparse_mm_reduce_impl_backward(
        sp, grad_out, w, reduce, arg_out, mask
    )


@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test__sparse_mm_reduce_impl_backward(reduce):
    torch.manual_seed(0)
    sp = _make_csr((4, 5))
    w = torch.randn(5, 3, dtype=torch.float32, device="cpu")
    fwd = torch.ops.aten._sparse_mm_reduce_impl(sp, w, reduce)[0]
    grad_out = torch.randn_like(fwd)

    gs_ref, go_ref = _aten_backward(sp, grad_out, w, reduce)
    gs_tri, go_tri = _sparse_mm_reduce_impl_backward(sp, grad_out, w, reduce=reduce)

    assert gs_tri.layout == torch.sparse_csr
    assert gs_tri.shape == gs_ref.shape
    torch.testing.assert_close(gs_tri.values(), gs_ref.values(), rtol=1e-5, atol=1e-5)
    assert torch.equal(gs_tri.crow_indices(), gs_ref.crow_indices())
    assert torch.equal(gs_tri.col_indices(), gs_ref.col_indices())
    torch.testing.assert_close(go_tri, go_ref, rtol=1e-5, atol=1e-5)


def test__sparse_mm_reduce_impl_backward_output_mask():
    torch.manual_seed(0)
    sp = _make_csr((4, 5))
    w = torch.randn(5, 3, dtype=torch.float32, device="cpu")
    fwd = torch.ops.aten._sparse_mm_reduce_impl(sp, w, "sum")[0]
    grad_out = torch.randn_like(fwd)

    gs_ref, go_ref = _aten_backward(sp, grad_out, w, "sum", mask=(False, True))
    gs_tri, go_tri = _sparse_mm_reduce_impl_backward(
        sp, grad_out, w, reduce="sum", output_mask=(False, True)
    )

    assert gs_tri is None
    torch.testing.assert_close(go_tri, go_ref, rtol=1e-5, atol=1e-5)


def test__sparse_mm_reduce_impl_backward_strided_self_rejected():
    sp = torch.randn(4, 5)
    w = torch.randn(5, 3)
    grad_out = torch.randn(4, 3)
    with pytest.raises(NotImplementedError):
        _sparse_mm_reduce_impl_backward(sp, grad_out, w, reduce="sum")
