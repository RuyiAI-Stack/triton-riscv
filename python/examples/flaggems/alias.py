import torch
import triton
import triton.language as tl


@triton.jit
def _alias_backward_kernel(
    src_ptr,
    dst_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    vals = tl.load(src_ptr + offsets, mask=mask)
    tl.store(dst_ptr + offsets, vals, mask=mask)


def alias_backward(grad_output: torch.Tensor):
    """Materialize the alias input gradient with one pure Triton copy launch.

    The backward of ``aten::alias`` is the identity on the upstream gradient;
    a fresh output buffer is filled element-for-element from the gradient so
    the returned tensor owns its storage.  Empty gradients return an
    allocated empty tensor without a launch.
    """
    out = torch.empty_like(grad_output)
    n_elements = out.numel()
    if n_elements == 0:
        return out
    # Ensure contiguous memory for efficient linear copy
    src = grad_output.contiguous() if not grad_output.is_contiguous() else grad_output
    if not out.is_contiguous():
        out = out.contiguous()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _alias_backward_kernel[grid](src, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class AliasFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self):
        # Returning an input from a custom Function creates the same
        # differentiable aliasing view as aten::alias without moving any data.
        return self

    @staticmethod
    def backward(ctx, grad_output):
        return alias_backward(grad_output)


def alias(self):
    """Return a view aliasing self's storage (aten::alias), never a copy.

    Under autograd the view is created through a custom Function so the
    gradient path is exposed; with grad disabled (or a leaf that does not
    require grad) the result is a distinct view object built with
    as_strided over the same storage, shape, strides and offset.
    """
    if torch.is_grad_enabled() and self.requires_grad:
        return AliasFunction.apply(self)
    # aten::alias returns a distinct view object even when autograd is
    # disabled; as_strided rebuilds it without copying any data.
    return self.as_strided(self.shape, self.stride(), self.storage_offset())
