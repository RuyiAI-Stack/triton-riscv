from pathlib import Path
import math
import sys
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def upsample_linear1d_kernel(
    input_ptr,
    output_ptr,
    NC,
    W_in,
    W_out,
    scale,
    bias,
    BLOCK_SIZE: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_w = tl.program_id(1)

    base_in = pid_nc * W_in
    base_out = pid_nc * W_out

    offs_w = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (pid_nc < NC) & (offs_w < W_out)

    offs_w_f = offs_w.to(tl.float32)

    src = offs_w_f * scale + bias

    src = tl.maximum(0.0, tl.minimum(src, W_in - 1.0))

    lower = tl.floor(src).to(tl.int32)
    upper = tl.minimum(lower + 1, W_in - 1)

    t = src - lower.to(tl.float32)
    w0 = 1.0 - t
    w1 = t

    x0 = tl.load(input_ptr + base_in + lower, mask=mask)
    x1 = tl.load(input_ptr + base_in + upper, mask=mask)

    x0_f = x0.to(tl.float32)
    x1_f = x1.to(tl.float32)

    out = w0 * x0_f + w1 * x1_f

    out = out.to(x0.dtype)
    tl.store(output_ptr + base_out + offs_w, out, mask=mask)


def upsample_linear1d(
    self: torch.Tensor,
    output_size,
    align_corners: bool,
    scales: float = None,
):
    assert self.ndim == 3, "Input must be [N, C, W]"

    N, C, W_in = self.shape
    NC = N * C

    if output_size is not None:
        W_out = int(
            output_size[0] if isinstance(output_size, (list, tuple)) else output_size
        )
    else:
        assert scales is not None
        W_out = int(math.floor(W_in * scales))

    inp = self.contiguous().view(NC, W_in)
    out = torch.empty((NC, W_out), device=self.device, dtype=self.dtype)

    if align_corners:
        if W_out > 1:
            scale_val = (W_in - 1.0) / (W_out - 1.0)
        else:
            scale_val = 0.0
        bias_val = 0.0
    else:
        if scales is not None:
            real_scale = 1.0 / scales
        else:
            real_scale = W_in / W_out

        scale_val = real_scale
        bias_val = 0.5 * real_scale - 0.5

    BLOCK_SIZE = 256
    grid = (NC, triton.cdiv(W_out, BLOCK_SIZE))

    upsample_linear1d_kernel[grid](
        inp,
        out,
        NC,
        W_in,
        W_out,
        scale_val,
        bias_val,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return out.view(N, C, W_out)


def bench_upsample_linear1d(input_shape, output_size):
    x = torch.randn(input_shape, device="cpu", dtype=torch.float32)
    input_label = "x".join(map(str, input_shape))
    output_label = "x".join(map(str, output_size))
    return benchmark.compare_providers(
        f"upsample_linear1d({input_label} -> {output_label})",
        {
            "torch": lambda: F.interpolate(
                x, size=output_size, mode="linear", align_corners=False
            ),
            "triton-riscv": lambda: upsample_linear1d(x, output_size, False),
        },
        rtol=2e-4,
        atol=2e-5,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for input_shape, output_size in [
        ((1241, 2, 16384), (32768,)),
        ((2434, 4, 12288), (8192,)),
        ((2063, 1, 8192), (32768,)),
    ]:
        bench_upsample_linear1d(input_shape, output_size)
