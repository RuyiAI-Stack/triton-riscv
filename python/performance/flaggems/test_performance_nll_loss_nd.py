from pathlib import Path
import sys
import torch.nn.functional as F
import triton.language as tl
import triton
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss_backward_kernel(
    out_grad_ptr,
    tgt_ptr,
    wgt_ptr,
    inp_grad_ptr,
    ignore_index,
    total_weight,
    N,
    C,
    reduction: tl.constexpr = 1,
    BLOCK_N: tl.constexpr = 128,
):
    pid_n = tl.program_id(0)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_n = offsets_n < N

    tgt = tl.load(tgt_ptr + offsets_n, mask=mask_n, other=ignore_index)
    ignore_mask = (tgt != ignore_index) & mask_n
    valid_tgt = ((tgt >= 0) & (tgt < C)) | (tgt == ignore_index) | ~mask_n
    assert valid_tgt, "Invalid target value"
    safe_tgt = tl.where(ignore_mask, tgt, 0)

    if wgt_ptr is None:
        wgt_tgt = ignore_mask.to(tl.float32)
    else:
        wgt_tgt = tl.load(wgt_ptr + safe_tgt, mask=ignore_mask, other=0).to(tl.float32)

    if reduction == 0:
        out_grad_ptrs = out_grad_ptr + offsets_n
        out_grad = tl.load(out_grad_ptrs, mask=mask_n, other=0).to(tl.float32)
    else:
        out_grad = tl.load(out_grad_ptr).to(tl.float32)

    if reduction == 1:
        total_w = tl.load(total_weight).to(tl.float32)
    else:
        total_w = 1

    inp_grad = tl.where(ignore_mask, -1 * out_grad * wgt_tgt / total_w, 0)
    inp_grad_ptrs = inp_grad_ptr + offsets_n * C + safe_tgt
    tl.store(inp_grad_ptrs, inp_grad, mask=ignore_mask)


def nll_loss_backward(
    grad_output,
    self,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
    total_weight=None,
):
    N = 1 if self.ndim == 1 else self.shape[0]
    C = self.shape[-1]

    grad_output = grad_output.contiguous()
    target = target.contiguous()
    weight = None if weight is None else weight.contiguous()

    grad_input = torch.zeros_like(self).contiguous()

    BLOCK_N = 128
    grid = (triton.cdiv(N, BLOCK_N),)

    nll_loss_backward_kernel[grid](
        grad_output,
        target,
        weight,
        grad_input,
        ignore_index,
        total_weight,
        N,
        C,
        reduction=reduction,
        BLOCK_N=BLOCK_N,
    )

    return grad_input


@triton.jit
def nll_loss_nd_backward_kernel(
    grad_out_ptr,
    target_ptr,
    weight_ptr,
    grad_in_ptr,
    total_weight_ptr,
    C,
    S,
    stride_in_n,
    stride_in_c,
    stride_in_s,
    stride_tgt_n,
    stride_tgt_s,
    stride_go_n,
    stride_go_s,
    ignore_index,
    HAS_WEIGHT: tl.constexpr,
    REDUCTION: tl.constexpr,
    BLOCK_S: tl.constexpr = 1024,
):
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)

    s_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = s_offsets < S

    tgt_offsets = pid_n * stride_tgt_n + s_offsets * stride_tgt_s
    t = tl.load(target_ptr + tgt_offsets, mask=mask_s, other=ignore_index).to(tl.int32)

    valid = mask_s & (t != ignore_index) & (t >= 0) & (t < C)

    if REDUCTION == 0:  # none
        out_grad_offsets = pid_n * stride_go_n + s_offsets * stride_go_s
        out_grad = tl.load(grad_out_ptr + out_grad_offsets, mask=valid, other=0.0).to(
            tl.float32
        )
    else:  # mean or sum
        out_grad = tl.load(grad_out_ptr).to(tl.float32)

    if HAS_WEIGHT:
        w = tl.load(weight_ptr + t, mask=valid, other=0.0).to(tl.float32)
    else:
        w = tl.where(valid, 1.0, 0.0).to(tl.float32)

    if REDUCTION == 1:  # mean
        total_weight = tl.load(total_weight_ptr).to(tl.float32)
        grad_in_val = tl.where(total_weight != 0.0, -w * out_grad / total_weight, 0.0)
    else:  # sum or none
        grad_in_val = -w * out_grad

    in_offsets = pid_n * stride_in_n + t * stride_in_c + s_offsets * stride_in_s
    tl.store(
        grad_in_ptr + in_offsets,
        grad_in_val.to(grad_in_ptr.dtype.element_ty),
        mask=valid,
    )


def nll_loss_nd_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor = None,
    reduction: int = 1,
    ignore_index: int = -100,
    total_weight: torch.Tensor = None,
):
    if input.dim() < 3:
        return nll_loss_backward(
            grad_output,
            input,
            target,
            weight=weight,
            reduction=reduction,
            ignore_index=ignore_index,
            total_weight=total_weight,
        )
    else:
        grad_input = torch.zeros_like(input)

        N = input.shape[0]
        C = input.shape[1]
        S = input.numel() // (N * C)

        grad_inp = grad_input.reshape(N, C, S)
        tgt = target.reshape(N, S)

        stride_in_n, stride_in_c, stride_in_s = grad_inp.stride()
        stride_tgt_n, stride_tgt_s = tgt.stride()

        if weight is None:
            has_weight = False
            w = input
        else:
            has_weight = True
            w = weight.contiguous()

        if reduction == 0:
            grad_out = grad_output.reshape(N, S)
            stride_go_n, stride_go_s = grad_out.stride()
        else:
            grad_out = grad_output
            stride_go_n, stride_go_s = 0, 0

        BLOCK_S = 1024
        grid = (triton.cdiv(S, BLOCK_S), N)

        nll_loss_nd_backward_kernel[grid](
            grad_out,
            tgt,
            w,
            grad_input,
            total_weight,
            C,
            S,
            stride_in_n,
            stride_in_c,
            stride_in_s,
            stride_tgt_n,
            stride_tgt_s,
            stride_go_n,
            stride_go_s,
            ignore_index,
            HAS_WEIGHT=has_weight,
            REDUCTION=reduction,
            BLOCK_S=BLOCK_S,
        )

        return grad_input


@triton.jit(do_not_specialize=["ignore_index"])
def nll_loss_forward_kernel(
    inp_ptr,
    tgt_ptr,
    wgt_ptr,
    out_ptr,
    ignore_index,
    N,
    C,
    reduction: tl.constexpr = 1,
    BLOCK_N: tl.constexpr = 128,
):
    pid_n = tl.program_id(0)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_n = offsets_n < N

    tgt = tl.load(tgt_ptr + offsets_n, mask=mask_n, other=ignore_index)
    ignore_mask = (tgt != ignore_index) & mask_n
    valid_tgt = ((tgt >= 0) & (tgt < C)) | (tgt == ignore_index) | ~mask_n
    assert valid_tgt, "Invalid target value"
    safe_tgt = tl.where(ignore_mask, tgt, 0)

    if wgt_ptr is None:
        wgt_tgt = ignore_mask.to(tl.float32)
    else:
        wgt_tgt = tl.load(wgt_ptr + safe_tgt, mask=ignore_mask, other=0).to(tl.float32)

    inp_tgt_ptrs = inp_ptr + offsets_n * C + safe_tgt
    inp_tgt = tl.load(inp_tgt_ptrs, mask=ignore_mask, other=0).to(tl.float32)
    out = inp_tgt * wgt_tgt * -1

    # none
    if reduction == 0:
        tl.store(out_ptr + offsets_n, out, mask=mask_n)
    # mean
    elif reduction == 1:
        total_out = tl.sum(out)
        total_wgt = tl.sum(wgt_tgt)
        tl.atomic_add(out_ptr, total_out, sem="relaxed")  # output
        tl.atomic_add(out_ptr + 1, total_wgt, sem="relaxed")  # weight
        tl.atomic_add(out_ptr + 2, 1, sem="release")  # counter
        counter = tl.load(out_ptr + 2)
        if counter == tl.num_programs(0):
            total_out = tl.load(out_ptr)
            total_wgt = tl.load(out_ptr + 1)
            tl.store(out_ptr + 3, total_out / total_wgt)
    # sum
    else:
        total_out = tl.sum(out)
        tl.atomic_add(out_ptr, total_out, sem="relaxed")


def nll_loss_forward(
    self,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
):
    shape = list(target.shape)
    N = 1 if self.ndim == 1 else self.shape[0]
    C = self.shape[-1]
    assert target.numel() == N, "Invalid target size"

    self = self.contiguous()
    target = target.contiguous()
    weight = None if weight is None else weight.contiguous()

    if reduction == 0:
        out = torch.empty(shape, dtype=self.dtype, device=self.device)
    elif reduction == 1:
        out = torch.zeros(
            [4],
            dtype=torch.float32,
            device=self.device,
        )
    else:
        out = torch.zeros([], dtype=torch.float32, device=self.device)

    BLOCK_N = 128
    grid = (triton.cdiv(N, BLOCK_N),)
    nll_loss_forward_kernel[grid](
        self,
        target,
        weight,
        out,
        ignore_index,
        N,
        C,
        reduction=reduction,
        BLOCK_N=BLOCK_N,
    )

    if reduction == 0:
        output = out
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)
    elif reduction == 1:
        out = out.to(self.dtype)
        output = out[3]
        total_weight = out[1]
    else:
        output = out.to(self.dtype)
        total_weight = torch.empty([], dtype=self.dtype, device=self.device)

    return output, total_weight


@triton.jit
def nll_loss_nd_forward_kernel(
    input_ptr,
    target_ptr,
    weight_ptr,
    out_ptr,
    scratch_ptr,
    C,
    S,
    stride_in_n,
    stride_in_c,
    stride_in_s,
    stride_tgt_n,
    stride_tgt_s,
    ignore_index,
    HAS_WEIGHT: tl.constexpr,
    REDUCTION: tl.constexpr,
    BLOCK_S: tl.constexpr = 1024,
):
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)

    s_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = s_offsets < S

    tgt_offsets = pid_n * stride_tgt_n + s_offsets * stride_tgt_s
    t = tl.load(target_ptr + tgt_offsets, mask=mask_s, other=ignore_index).to(tl.int32)

    valid = mask_s & (t != ignore_index) & (t >= 0) & (t < C)

    in_offsets = pid_n * stride_in_n + t * stride_in_c + s_offsets * stride_in_s
    val = tl.load(input_ptr + in_offsets, mask=valid, other=0.0).to(tl.float32)

    if HAS_WEIGHT:
        w = tl.load(weight_ptr + t, mask=valid, other=0.0).to(tl.float32)
        loss_val = tl.where(valid, -val * w, 0.0)
    else:
        w = tl.where(valid, 1.0, 0.0).to(tl.float32)
        loss_val = tl.where(valid, -val, 0.0)

    # none
    if REDUCTION == 0:
        out_offset = pid_n * S + s_offsets
        tl.store(
            out_ptr + out_offset,
            loss_val.to(out_ptr.dtype.element_ty),
            mask=mask_s,
        )
    else:
        block_loss_sum = tl.sum(loss_val, axis=0)
        # mean
        if REDUCTION == 1:
            block_weight_sum = tl.sum(w, axis=0)

            tl.atomic_add(scratch_ptr, block_loss_sum, sem="relaxed")
            tl.atomic_add(scratch_ptr + 1, block_weight_sum, sem="relaxed")

            old_cnt = tl.atomic_add(scratch_ptr + 2, 1.0, sem="release")

            total_programs = tl.num_programs(0) * tl.num_programs(1)

            if old_cnt == total_programs - 1.0:
                total_loss = tl.load(scratch_ptr)
                total_weight = tl.load(scratch_ptr + 1)
                final_val = tl.where(
                    total_weight == 0.0, 0.0, total_loss / total_weight
                )
                tl.store(out_ptr, final_val.to(out_ptr.dtype.element_ty))
        # Sum
        else:
            tl.atomic_add(scratch_ptr, block_loss_sum, sem="relaxed")

            old_cnt = tl.atomic_add(scratch_ptr + 2, 1.0, sem="release")
            total_programs = tl.num_programs(0) * tl.num_programs(1)

            if old_cnt == total_programs - 1.0:
                total_loss = tl.load(scratch_ptr)
                tl.store(out_ptr, total_loss.to(out_ptr.dtype.element_ty))


def nll_loss_nd_forward(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor = None,
    reduction: int = 1,
    ignore_index: int = -100,
):
    if input.dim() < 3:
        out, total_weight = nll_loss_forward(
            input,
            target,
            weight=weight,
            reduction=reduction,
            ignore_index=ignore_index,
        )
        return out, total_weight
    else:
        N = input.shape[0]
        C = input.shape[1]
        S = input.numel() // (N * C)

        inp = input.reshape(N, C, S)

        if target.numel() != N * S:
            raise ValueError(
                f"Target size {target.shape} doesn't match input size (N={N}, S={S})"
            )
        else:
            tgt = target.reshape(N, S)

        stride_in_n, stride_in_c, stride_in_s = inp.stride()
        stride_tgt_n, stride_tgt_s = tgt.stride()

        if weight is None:
            has_weight = False
            w = input
        else:
            has_weight = True
            if weight.numel() != C:
                raise ValueError(f"Weight shape {weight.shape} must be ({C},)")
            w = weight.contiguous()

        if reduction not in [0, 1, 2]:
            raise ValueError("reduction must be 0 ('none'), 1 ('mean'), or 2 ('sum')")

        BLOCK_S = 1024
        grid = (triton.cdiv(S, BLOCK_S), N)
        if reduction == 0:
            out = torch.empty((N, S), device=input.device, dtype=input.dtype)
            scratch = torch.empty(1, device=input.device)

            nll_loss_nd_forward_kernel[grid](
                inp,
                tgt,
                w,
                out,
                scratch,
                C,
                S,
                stride_in_n,
                stride_in_c,
                stride_in_s,
                stride_tgt_n,
                stride_tgt_s,
                ignore_index,
                HAS_WEIGHT=has_weight,
                REDUCTION=reduction,
                BLOCK_S=BLOCK_S,
            )

            if target.dim() == input.dim() - 1:
                res = out.view_as(target)
            else:
                res = out.reshape(target.shape)

            total_weight = torch.empty([], device=input.device, dtype=input.dtype)
            return res, total_weight

        else:
            out = torch.empty(1, device=input.device, dtype=input.dtype)
            scratch = torch.zeros(3, device=input.device, dtype=torch.float32)

            nll_loss_nd_forward_kernel[grid](
                inp,
                tgt,
                w,
                out,
                scratch,
                C,
                S,
                stride_in_n,
                stride_in_c,
                stride_in_s,
                stride_tgt_n,
                stride_tgt_s,
                ignore_index,
                HAS_WEIGHT=has_weight,
                REDUCTION=reduction,
                BLOCK_S=BLOCK_S,
            )
            out = out[0]

            if reduction == 1:
                total_weight = scratch[1]
            else:
                total_weight = torch.empty([], device=input.device, dtype=input.dtype)

            return out, total_weight


def nll_loss_nd(input, target, weight=None, reduction=1, ignore_index=-100):
    out, total_weight = nll_loss_nd_forward(
        input, target, weight, reduction, ignore_index
    )
    if input.requires_grad:

        class NLLLossNdFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp, tgt, w, red, ign):
                out, tw = nll_loss_nd_forward(inp, tgt, w, red, ign)
                ctx.save_for_backward(inp, tgt, w, tw)
                ctx.reduction = red
                ctx.ignore_index = ign
                return out

            @staticmethod
            def backward(ctx, grad_output):
                inp, tgt, w, tw = ctx.saved_tensors
                grad = nll_loss_nd_backward(
                    grad_output,
                    inp,
                    tgt,
                    w,
                    ctx.reduction,
                    ctx.ignore_index,
                    tw,
                )
                return grad, None, None, None, None

        return NLLLossNdFn.apply(input, target, weight, reduction, ignore_index)
    return out


def bench_nll_loss_nd(rows):
    torch.manual_seed(99)
    x = F.log_softmax(torch.randn(rows, 16, 32), dim=1)
    y = torch.randint(0, 16, (rows, 32))
    return benchmark.compare_providers(
        f"nll_loss_nd(rows={rows})",
        {
            "torch": lambda: F.nll_loss(x, y, reduction="none"),
            "triton-riscv": lambda: nll_loss_nd(x, y, None, 0, -100),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [2206411, 2824206, 3596449]:
        bench_nll_loss_nd(rows)
