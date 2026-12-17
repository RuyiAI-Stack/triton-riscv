from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl


@triton.jit
def _functional_sym_constrain_range_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, x, mask=mask)


def _functional_sym_constrain_range(*args, **kwargs):
    """Identity copy of the dependency token.

    The symbolic range constraint is recorded by torch's symbolic tracing,
    not at runtime; like aten (whose CPU kernel returns dep_token.clone()),
    the runtime behavior is a value-preserving copy of the first tensor
    argument: contiguous non-empty tensors go through the Triton copy kernel,
    everything else falls back to a host clone.
    """
    tensor_arg = None
    for a in args:
        if isinstance(a, torch.Tensor):
            tensor_arg = a
            break
    if tensor_arg is None:
        for v in kwargs.values():
            if isinstance(v, torch.Tensor):
                tensor_arg = v
                break

    if tensor_arg is not None:
        if tensor_arg.is_contiguous() and tensor_arg.numel() > 0:
            n_elements = tensor_arg.numel()
            output = torch.empty_like(tensor_arg)
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            _functional_sym_constrain_range_kernel[grid](
                tensor_arg, output, n_elements, BLOCK_SIZE=BLOCK_SIZE
            )
            return output
        # Fallback for non-contiguous or empty tensors
        return tensor_arg.clone()

    # Fallback: return args[0] if no tensor was found
    return args[0] if len(args) > 0 else None


def bench__functional_sym_constrain_range(scale):
    torch.manual_seed(99)
    min_val = 1
    max_val = 10
    dep_token = torch.randn(256 * scale, dtype=torch.float32)
    return benchmark.compare_providers(
        f"_functional_sym_constrain_range(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._functional_sym_constrain_range(
                5, min_val, max_val, dep_token
            ),
            "triton-riscv": lambda: _functional_sym_constrain_range(
                5, min_val, max_val, dep_token
            ),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [1686111, 2158222, 2748360]:
        bench__functional_sym_constrain_range(scale)
