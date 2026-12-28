from pathlib import Path
import sys
import torch.nn.functional as F
import logging
import triton.language as tl
import triton
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


logger = logging.getLogger(__name__)


class _FixedKernel:
    def __init__(self, fn, cfg, reset_to_zero):
        self.fn = fn
        self.arg_names = fn.arg_names
        self.cfg = cfg
        self.reset_to_zero = tuple(reset_to_zero)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(*args, grid=grid, **kwargs)

    def run(self, *args, **kwargs):
        kwargs.setdefault("warmup", False)
        for name, value in self.cfg.kwargs.items():
            kwargs.setdefault(name, value)
        arguments = dict(zip(self.arg_names, args)) | kwargs
        if not kwargs.get("warmup", False):
            for name in self.reset_to_zero:
                arguments[name].zero_()
            if self.cfg.pre_hook is not None:
                self.cfg.pre_hook(arguments)
        return self.fn.run(*args, **kwargs)


def fixed_config(configs, key=(), reset_to_zero=None, **options):
    if not configs:
        raise ValueError("A concrete CPU launch configuration is required")
    # restore_value only protects inputs during repeated autotuning trials.
    # There are no trials here: the selected kernel executes once.
    if options.get("pre_hook") or options.get("post_hook"):
        raise ValueError(
            "This operator needs an explicit CPU adaptation of its tuning hooks"
        )
    cfg = configs[0]
    return lambda fn: _FixedKernel(fn, cfg, reset_to_zero or ())


@fixed_config(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=1),
    ],
    key=["numel"],
)
@triton.jit
def max_unpool3d_kernel(
    input_ptr,
    indices_ptr,
    output_ptr,
    in_stride_n,
    in_stride_c,
    out_stride_n,
    out_stride_c,
    out_stride_d,
    out_stride_h,
    out_stride_w,
    in_n,
    in_c,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    numel: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    max_unpool3d: scatter values from input to output based on indices.
    - input: pooled tensor of shape (N, C, in_d, in_h, in_w)
    - indices: tensor of same shape as input, containing linear indices in output space
    - output: unpooled tensor of shape (N, C, out_d, out_h, out_w)
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    nc_idx = offsets // (in_d * in_h * in_w)
    in_offset = offsets % (in_d * in_h * in_w)
    n_idx = nc_idx // in_c
    c_idx = nc_idx % in_c
    input_base = n_idx * in_stride_n + c_idx * in_stride_c
    indices_base = n_idx * in_stride_n + c_idx * in_stride_c
    vals = tl.load(input_ptr + input_base + in_offset, mask=mask, other=0.0)
    idxs = tl.load(indices_ptr + indices_base + in_offset, mask=mask, other=-1)
    d_out = idxs // (out_h * out_w)
    remainder = idxs % (out_h * out_w)
    h_out = remainder // out_w
    w_out = remainder % out_w
    valid = (
        (d_out >= 0)
        & (d_out < out_d)
        & (h_out >= 0)
        & (h_out < out_h)
        & (w_out >= 0)
        & (w_out < out_w)
        & (idxs >= 0)
    )
    out_base = n_idx * out_stride_n + c_idx * out_stride_c
    out_offsets = (
        out_base + d_out * out_stride_d + h_out * out_stride_h + w_out * out_stride_w
    )
    tl.store(output_ptr + out_offsets, vals, mask=mask & valid)


def max_unpool3d(
    input: torch.Tensor,
    indices: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    output_size=None,
):
    logger.debug("GEMS MAX_UNPOOL3D")
    input = input.contiguous()
    indices = indices.contiguous()
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size,) * 3
    if stride is None:
        stride = kernel_size
    elif isinstance(stride, int):
        stride = (stride,) * 3
    if isinstance(padding, int):
        padding = (padding,) * 3
    in_n, in_c, in_d, in_h, in_w = input.shape
    if output_size is None:
        out_d = (in_d - 1) * stride[0] - 2 * padding[0] + kernel_size[0]
        out_h = (in_h - 1) * stride[1] - 2 * padding[1] + kernel_size[1]
        out_w = (in_w - 1) * stride[2] - 2 * padding[2] + kernel_size[2]
        output_size = (out_d, out_h, out_w)
    out_d, out_h, out_w = output_size
    output = torch.zeros(
        (in_n, in_c, out_d, out_h, out_w), device=input.device, dtype=input.dtype
    )
    if output.numel() == 0:
        return output
    numel = in_n * in_c * in_d * in_h * in_w

    def grid(meta):
        return (triton.cdiv(numel, meta["BLOCK_SIZE"]),)

    max_unpool3d_kernel[grid](
        input,
        indices,
        output,
        input.stride(0),
        input.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        output.stride(4),
        in_n,
        in_c,
        in_d,
        in_h,
        in_w,
        out_d,
        out_h,
        out_w,
        numel,
    )
    return output


def bench_max_unpool3d(batch):
    torch.manual_seed(99)
    x = torch.randn((batch, 4) + (12, 16, 20), dtype=torch.float32)
    y, indices = F.max_pool3d(x, 2, 2, return_indices=True)
    return benchmark.compare_providers(
        f"max_unpool3d(batch={batch})",
        {
            "torch": lambda: F.max_unpool3d(
                y, indices, 2, stride=2, output_size=x.shape
            ),
            "triton-riscv": lambda: max_unpool3d(
                y, indices, 2, stride=2, output_size=x.shape[-3:]
            ),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for batch in [14247, 18236, 23222]:
        bench_max_unpool3d(batch)
