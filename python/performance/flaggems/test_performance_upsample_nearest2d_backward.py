# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Ported from FlagOpen/FlagGems 599c5ba05c86, src/flag_gems/ops/upsample_nearest2d_backward.py.

from pathlib import Path
import sys
import torch.nn.functional as F
import torch
import triton.language as tl
import triton
import warnings
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_ASCEND_SIZE_ONLY = False


_CEIL_BACKWARD = "cpu" in (
    "nvidia",
    "ascend",
    "mthreads",
    "hygon",
    "iluvatar",
    "thead",
    "metax",
)


@triton.jit
def _nearest2d_backward_bound(
    index,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    SCALE: tl.constexpr,
    CEIL_BACKWARD: tl.constexpr,
):
    if CEIL_BACKWARD:
        bound = tl.minimum(tl.ceil(index.to(tl.float32) * SCALE), OUTPUT).to(
            index.dtype
        )
    elif INPUT == OUTPUT:
        bound = index.to(index.dtype)
    elif OUTPUT == 2 * INPUT:
        bound = index.to(index.dtype) * 2
    elif SCALE == 0:
        bound = tl.where(index == 0, 0, OUTPUT).to(index.dtype)
    else:
        bound = tl.minimum(tl.ceil(tl.div_rn(index.to(tl.float32), SCALE)), OUTPUT).to(
            index.dtype
        )
        left = (bound > 0) & ((bound - 1).to(tl.float32) * SCALE >= index)
        while tl.max(left.to(tl.int32), 0) != 0:
            bound -= left.to(index.dtype)
            left = (bound > 0) & ((bound - 1).to(tl.float32) * SCALE >= index)
        right = (bound < OUTPUT) & (bound.to(tl.float32) * SCALE < index)
        while tl.max(right.to(tl.int32), 0) != 0:
            bound += right.to(index.dtype)
            right = (bound < OUTPUT) & (bound.to(tl.float32) * SCALE < index)
        bound = tl.where(index == INPUT, OUTPUT, bound)
    return bound


@triton.jit
def _upsample_nearest2d_backward_kernel(
    GO,
    GI,
    TOTAL: tl.constexpr,
    C: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    GO_N: tl.constexpr,
    GO_C: tl.constexpr,
    GO_H: tl.constexpr,
    GO_W: tl.constexpr,
    GI_N: tl.constexpr,
    GI_C: tl.constexpr,
    GI_H: tl.constexpr,
    GI_W: tl.constexpr,
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    CEIL_BACKWARD: tl.constexpr,
    CHANNELS_LAST: tl.constexpr,
    IDENTITY: tl.constexpr,
    INT64_INDEX: tl.constexpr,
    H_STEPS: tl.constexpr,
    W_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if INT64_INDEX:
        pid = pid.to(tl.int64)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    valid = index < TOTAL
    if CHANNELS_LAST:
        channel = index % C
        iw = index // C % IW
        ih = index // (C * IW) % IH
        batch = index // (C * IW * IH)
    else:
        iw = index % IW
        ih = index // IW % IH
        channel = index // (IW * IH) % C
        batch = index // (C * IW * IH)
    output_offset = batch * GI_N + channel * GI_C + ih * GI_H + iw * GI_W
    input_base = batch * GO_N + channel * GO_C
    if IDENTITY:
        value = tl.load(GO + input_base + ih * GO_H + iw * GO_W, valid, other=0)
        tl.store(GI + output_offset, value, valid)
    else:
        h0 = _nearest2d_backward_bound(ih, IH, OH, SCALE_H, CEIL_BACKWARD)
        h1 = _nearest2d_backward_bound(ih + 1, IH, OH, SCALE_H, CEIL_BACKWARD)
        w0 = _nearest2d_backward_bound(iw, IW, OW, SCALE_W, CEIL_BACKWARD)
        w1 = _nearest2d_backward_bound(iw + 1, IW, OW, SCALE_W, CEIL_BACKWARD)
        if GI.dtype.element_ty == tl.float64:
            acc = tl.full((BLOCK,), 0, tl.float64)
        elif GI.dtype.element_ty == tl.uint8:
            acc = tl.full((BLOCK,), 0, tl.int32)
        else:
            acc = tl.full((BLOCK,), 0, tl.float32)
        if H_STEPS > 0:
            for step in tl.static_range(H_STEPS * W_STEPS):
                oy = h0 + step // W_STEPS
                ox = w0 + step % W_STEPS
                value = tl.load(
                    GO + input_base + oy * GO_H + ox * GO_W,
                    valid & (oy < h1) & (ox < w1),
                    other=0,
                )
                acc += value.to(acc.dtype)
        else:
            h_count = tl.max(tl.where(valid, h1 - h0, 0), 0)
            w_count = tl.max(tl.where(valid, w1 - w0, 0), 0)
            for dy in range(h_count):
                oy = h0 + dy
                for dx in range(w_count):
                    ox = w0 + dx
                    value = tl.load(
                        GO + input_base + oy * GO_H + ox * GO_W,
                        valid & (oy < h1) & (ox < w1),
                        other=0,
                    )
                    acc += value.to(acc.dtype)
        tl.store(GI + output_offset, acc, valid)


@triton.jit
def _upsample_nearest2d_backward_scalar_kernel(
    GO,
    GI,
    TOTAL: tl.constexpr,
    C: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    GO_N: tl.constexpr,
    GO_C: tl.constexpr,
    GO_H: tl.constexpr,
    GO_W: tl.constexpr,
    GI_N: tl.constexpr,
    GI_C: tl.constexpr,
    GI_H: tl.constexpr,
    GI_W: tl.constexpr,
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    for index in range(tl.program_id(0).to(tl.int64), TOTAL, tl.num_programs(0)):
        iw = index % IW
        ih = index // IW % IH
        channel = index // (IW * IH) % C
        batch = index // (C * IW * IH)
        input_base = GO + batch * GO_N + channel * GO_C
        output = GI + batch * GI_N + channel * GI_C + ih * GI_H + iw * GI_W
        if IDENTITY:
            value = tl.load(input_base + ih * GO_H + iw * GO_W)
        else:
            h0 = _nearest2d_backward_bound(ih, IH, OH, SCALE_H, True)
            h1 = _nearest2d_backward_bound(ih + 1, IH, OH, SCALE_H, True)
            w0 = _nearest2d_backward_bound(iw, IW, OW, SCALE_W, True)
            w1 = _nearest2d_backward_bound(iw + 1, IW, OW, SCALE_W, True)
            if GI.dtype.element_ty == tl.float64:
                value = tl.full((), 0, tl.float64)
            elif GI.dtype.element_ty == tl.uint8:
                value = tl.full((), 0, tl.int32)
            else:
                value = tl.full((), 0, tl.float32)
            for oy in range(h0, h1):
                for ox in range(w0, w1):
                    value += tl.load(input_base + oy * GO_H + ox * GO_W).to(value.dtype)
        tl.store(output, value)


def _upsample_nearest2d_backward(
    grad_output, output_size, input_size, scales_h, scales_w, grad_input
):
    if len(output_size) != 2 or len(input_size) != 4:
        raise RuntimeError("output_size must have length 2 and input_size length 4")
    n, c, ih, iw = input_size
    oh, ow = output_size
    if min(ih, iw, oh, ow) <= 0 or n < 0 or c < 0:
        raise RuntimeError("Input and output spatial sizes must be greater than 0")
    if grad_output.ndim != 4:
        raise RuntimeError("Expected grad_output to be a tensor of dimension 4")
    if tuple(grad_output.shape) != (n, c, oh, ow):
        raise RuntimeError("Expected grad_output to have the same shape as output")
    for scale in (scales_h, scales_w):
        if scale is not None and (not scale > 0):
            raise RuntimeError("Explicit scales must be greater than 0")
    if grad_output.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.uint8,
    ):
        raise RuntimeError("upsample_nearest2d_backward received an unsupported dtype")
    if grad_output.device.type != "cpu":
        raise RuntimeError("grad_output must be on the active accelerator backend")
    if grad_input is None:
        if grad_output.is_contiguous(memory_format=torch.channels_last):
            grad_input = torch.empty_strided(
                input_size,
                (c * ih * iw, 1, c * iw, c),
                dtype=grad_output.dtype,
                device=grad_output.device,
            )
        else:
            grad_input = torch.empty(
                input_size, dtype=grad_output.dtype, device=grad_output.device
            )
    else:
        if grad_input.dtype != grad_output.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {grad_output.dtype}, but got {grad_input.dtype} instead"
            )
        if grad_input.device != grad_output.device:
            raise RuntimeError(
                f"Expected out tensor to have device {grad_output.device}, but got {grad_input.device} instead"
            )
        if tuple(grad_input.shape) != tuple(input_size):
            if grad_input.numel():
                warnings.warn(
                    "An output with one or more elements was resized since it had a different shape from the required output shape.",
                    UserWarning,
                    stacklevel=3,
                )
            grad_input.resize_(input_size)
    total = n * c * ih * iw
    if total == 0:
        return grad_input
    if _CEIL_BACKWARD:
        scale_h = oh / ih if scales_h is None or _ASCEND_SIZE_ONLY else scales_h
        scale_w = ow / iw if scales_w is None or _ASCEND_SIZE_ONLY else scales_w
    else:
        scale_h = 1.0 / scales_h if scales_h is not None else ih / oh
        scale_w = 1.0 / scales_w if scales_w is not None else iw / ow
    if _CEIL_BACKWARD:
        scale_h = min(scale_h, float(oh))
        scale_w = min(scale_w, float(ow))
    int64_index = any(
        (
            sum(((size - 1) * stride for size, stride in zip(t.shape, t.stride())))
            > torch.iinfo(torch.int32).max
            for t in (grad_output, grad_input)
        )
    )
    identity = (ih, iw) == (oh, ow)
    if int64_index and (_ASCEND_SIZE_ONLY or "cpu" == "hygon"):
        _upsample_nearest2d_backward_scalar_kernel[min(total, 65535),](
            grad_output,
            grad_input,
            total,
            c,
            ih,
            iw,
            oh,
            ow,
            *grad_output.stride(),
            *grad_input.stride(),
            scale_h,
            scale_w,
            identity,
        )
        return grad_input
    h_steps, w_steps = (0, 0)
    block = 1024 if identity else 256
    _upsample_nearest2d_backward_kernel[triton.cdiv(total, block),](
        grad_output,
        grad_input,
        total,
        c,
        ih,
        iw,
        oh,
        ow,
        *grad_output.stride(),
        *grad_input.stride(),
        scale_h,
        scale_w,
        _CEIL_BACKWARD,
        grad_input.stride(1) == 1,
        identity,
        int64_index,
        h_steps,
        w_steps,
        block,
    )
    return grad_input


logger = logging.getLogger(__name__)


def upsample_nearest2d_backward(
    grad_output, output_size, input_size, scales_h=None, scales_w=None
):
    logger.debug("GEMS UPSAMPLE_NEAREST2D_BACKWARD")
    return _upsample_nearest2d_backward(
        grad_output, output_size, input_size, scales_h, scales_w, None
    )


def bench_upsample_nearest2d_backward(input_shape, output_size):
    x = torch.randn(input_shape, device="cpu", dtype=torch.float32, requires_grad=True)
    y = F.interpolate(x, size=output_size, mode="nearest")
    grad_output = torch.randn_like(y)
    input_label = "x".join(map(str, input_shape))
    output_label = "x".join(map(str, output_size))
    return benchmark.compare_providers(
        f"upsample_nearest2d_backward({input_label} -> {output_label})",
        {
            "torch": lambda: torch.autograd.grad(y, x, grad_output, retain_graph=True)[
                0
            ],
            "triton-riscv": lambda: upsample_nearest2d_backward(
                grad_output, output_size, input_shape
            ),
        },
        rtol=2e-4,
        atol=2e-5,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for input_shape, output_size in [
        ((1627, 2, 256, 256), (384, 512)),
        ((719, 4, 384, 320), (256, 320)),
        ((1476, 1, 192, 384), (384, 576)),
    ]:
        bench_upsample_nearest2d_backward(input_shape, output_size)
