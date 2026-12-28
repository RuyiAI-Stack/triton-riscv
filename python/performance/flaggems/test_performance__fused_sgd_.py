import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _fused_sgd_kernel(
    param,
    grad,
    momentum_buffer,
    n,
    lr,
    BLOCK_SIZE: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    out_dtype: tl.constexpr,
    weight_decay: tl.constexpr,
    momentum: tl.constexpr,
    dampening: tl.constexpr,
    nesterov: tl.constexpr,
    maximize: tl.constexpr,
    is_first_step: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    param_load = tl.load(param + offsets, mask=mask, other=0.0).to(ACC_DTYPE)
    grad_load = tl.load(grad + offsets, mask=mask, other=0.0).to(ACC_DTYPE)

    if maximize:
        grad_load = -grad_load
    if weight_decay != 0:
        grad_load = grad_load + param_load * weight_decay

    if momentum != 0:
        if is_first_step:
            buf = grad_load
        else:
            buf_load = tl.load(momentum_buffer + offsets, mask=mask, other=0.0).to(
                ACC_DTYPE
            )
            buf = momentum * buf_load + (1 - dampening) * grad_load
        tl.store(momentum_buffer + offsets, buf.to(out_dtype), mask=mask)
        if nesterov:
            update = grad_load + momentum * buf
        else:
            update = buf
    else:
        update = grad_load

    param_new = param_load - lr * update
    tl.store(param + offsets, param_new.to(out_dtype), mask=mask)


def _fused_sgd_(
    self,
    grads,
    momentum_buffer_list,
    *,
    weight_decay=0.0,
    momentum=0.0,
    lr=0.0,
    dampening=0.0,
    nesterov=False,
    maximize=False,
    is_first_step=False,
    grad_scale=None,
    found_inf=None,
):
    n_params = len(self)
    if len(grads) != n_params:
        raise RuntimeError("_fused_sgd_: grads length mismatch")
    if momentum != 0 and len(momentum_buffer_list) != n_params:
        raise RuntimeError("_fused_sgd_: momentum_buffer_list length mismatch")

    if found_inf is not None and found_inf.item() == 1:
        return None

    for i in range(n_params):
        param = self[i]
        grad = grads[i]
        buf = momentum_buffer_list[i] if momentum != 0 else param
        if grad_scale is not None:
            grad = grad / grad_scale
            grads[i].copy_(grad)
        if momentum != 0 and is_first_step:
            buf.copy_(grad)
            momentum_buffer_list[i] = buf

        acc_dtype = tl.float64 if param.dtype == torch.float64 else tl.float32
        out_dtype = tl.float64 if param.dtype == torch.float64 else tl.float32
        n = param.numel()
        BLOCK_SIZE = min(max(triton.next_power_of_2(n), 128), 4096)
        _fused_sgd_kernel[(triton.cdiv(n, BLOCK_SIZE),)](
            param,
            grads[i],
            momentum_buffer_list[i] if momentum != 0 else param,
            n,
            lr,
            BLOCK_SIZE,
            acc_dtype,
            out_dtype,
            weight_decay,
            momentum,
            dampening,
            nesterov,
            maximize,
            is_first_step,
        )
    return None


def restore(value, pattern):
    flat = value.view(-1)
    end = flat.numel() // pattern.numel() * pattern.numel()
    if end:
        flat[:end].view(-1, pattern.numel()).copy_(pattern)
    if end < flat.numel():
        flat[end:].copy_(pattern[: flat.numel() - end])


def reset_state(current, patterns):
    for group, pattern in zip(current, patterns):
        for value in group:
            restore(value, pattern)


def bench__fused_sgd_(numel, tensors):
    sizes = [numel // tensors] * tensors
    sizes[-1] += numel % tensors
    patterns = [torch.rand(65536) * 2 - 1, torch.rand(65536) * 2 - 1, torch.rand(65536)]

    def new_state():
        groups = [
            [torch.empty(n, dtype=torch.float32) for n in sizes] for _ in range(3)
        ]
        return tuple(groups)

    ref_state = new_state()
    tri_state = new_state()
    scale = torch.tensor(0.5, dtype=torch.float32)

    def run_step(op, state):
        op(
            *state,
            lr=0.01,
            momentum=0.9,
            weight_decay=0.01,
            dampening=0.0,
            nesterov=False,
            maximize=False,
            is_first_step=False,
            grad_scale=scale,
        )
        return state

    benchmark.compare_providers(
        f"_fused_sgd_(numel={numel}, tensors={tensors})",
        {
            "torch": lambda: run_step(torch.ops.aten._fused_sgd_, ref_state),
            "triton-riscv": lambda: run_step(_fused_sgd_, tri_state),
        },
        prepare={
            "torch": lambda: reset_state(ref_state, patterns),
            "triton-riscv": lambda: reset_state(tri_state, patterns),
        },
        rtol=1e-6,
        atol=1e-7,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for numel, tensors in [(713031680, 32), (891289600, 128), (1069547520, 512)]:
        bench__fused_sgd_(numel, tensors)
