from pathlib import Path
import sys
import torch.nn.functional as F
import logging
import triton.language as tl
import triton
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _parse_pool3d_params(kernel_size, stride, padding, dilation):
    """Parse and validate 3-D pooling parameters.

    Each parameter can be an int (applied to all 3 spatial dims) or a
    3-element tuple/list (D, H, W).
    """

    def _parse_param(param, name, default=None):
        if param is None or (isinstance(param, (list, tuple)) and len(param) == 0):
            return default
        if isinstance(param, int):
            return (param, param, param)
        if isinstance(param, (list, tuple)) and len(param) == 3:
            return tuple(param)
        raise ValueError(f"Invalid {name}: {param}")

    kd, kh, kw = _parse_param(kernel_size, "kernel_size")
    sd, sh, sw = _parse_param(stride, "stride", default=(kd, kh, kw))
    pd, ph, pw = _parse_param(padding, "padding", default=(0, 0, 0))
    dd, dh, dw = _parse_param(dilation, "dilation", default=(1, 1, 1))
    if sd <= 0 or sh <= 0 or sw <= 0:
        raise ValueError(f"stride must be positive, but got stride=({sd}, {sh}, {sw})")
    if pd < 0 or ph < 0 or pw < 0:
        raise ValueError(
            f"padding must be non-negative, but got padding=({pd}, {ph}, {pw})"
        )
    if dd <= 0 or dh <= 0 or dw <= 0:
        raise ValueError(
            f"dilation must be positive, but got dilation=({dd}, {dh}, {dw})"
        )
    return (kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw)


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
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
    ],
    key=["out_numel_per_nc"],
    reset_to_zero=["grad_input_ptr"],
)
@triton.jit
def max_pool3d_with_indices_backward_kernel(
    grad_output_ptr,
    indices_ptr,
    grad_input_ptr,
    in_d,
    in_h,
    in_w,
    out_d,
    out_h,
    out_w,
    out_numel_per_nc,
    in_numel_per_nc,
    BLOCK_SIZE: tl.constexpr,
):
    """Backward kernel for 3-D max pooling (scatter-based).

    Grid: (N * C, cdiv(out_D * out_H * out_W, BLOCK_SIZE))
    For each output position, read the index and scatter grad to the
    corresponding input position using atomic_add.
    """
    nc_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < out_numel_per_nc
    base_out = nc_idx * out_numel_per_nc
    grad_vals = tl.load(grad_output_ptr + base_out + offsets, mask=mask, other=0.0)
    idx_vals = tl.load(indices_ptr + base_out + offsets, mask=mask, other=-1)
    valid_mask = mask & (idx_vals >= 0)
    base_in = nc_idx * in_numel_per_nc
    tl.atomic_add(grad_input_ptr + base_in + idx_vals, grad_vals, mask=valid_mask)


def max_pool3d_with_indices_backward(
    grad_output: torch.Tensor,
    self: torch.Tensor,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode: bool,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Backward pass for 3-D max pooling with indices.

    Matches the ATen signature:
        aten::max_pool3d_with_indices_backward(
            Tensor grad_output, Tensor self, int[3] kernel_size,
            int[3] stride, int[3] padding, int[3] dilation,
            bool ceil_mode, Tensor indices) -> Tensor
    """
    logger.debug("GEMS MAX_POOL3D_WITH_INDICES_BACKWARD")
    out_dtype = grad_output.dtype
    grad_output = grad_output.contiguous().to(torch.float32)
    indices = indices.contiguous()
    _parse_pool3d_params(kernel_size, stride, padding, dilation)
    in_n, in_c, in_d, in_h, in_w = self.shape
    out_d, out_h, out_w = (
        grad_output.shape[2],
        grad_output.shape[3],
        grad_output.shape[4],
    )
    grad_input = torch.zeros_like(
        self, dtype=torch.float32, memory_format=torch.contiguous_format
    )
    if grad_input.numel() == 0:
        return grad_input.to(out_dtype)
    out_numel_per_nc = out_d * out_h * out_w
    in_numel_per_nc = in_d * in_h * in_w

    def grid(meta):
        return (in_n * in_c, triton.cdiv(out_numel_per_nc, meta["BLOCK_SIZE"]))

    max_pool3d_with_indices_backward_kernel[grid](
        grad_output,
        indices,
        grad_input,
        in_d,
        in_h,
        in_w,
        out_d,
        out_h,
        out_w,
        out_numel_per_nc,
        in_numel_per_nc,
    )
    return grad_input.to(out_dtype)


def bench_max_pool3d_with_indices_backward(batch):
    torch.manual_seed(99)
    x = torch.randn(batch, 4, 12, 16, 20, requires_grad=True)
    y, indices = F.max_pool3d(x, 2, 2, return_indices=True)
    grad = torch.randn_like(y)
    input_data = x.detach()
    return benchmark.compare_providers(
        f"max_pool3d_with_indices_backward(batch={batch})",
        {
            "torch": lambda: torch.autograd.grad(y, x, grad, retain_graph=True)[0],
            "triton-riscv": lambda: max_pool3d_with_indices_backward(
                grad, input_data, [2] * 3, [2] * 3, [0] * 3, [1] * 3, False, indices
            ),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for batch in [16384, 20971, 26705]:
        bench_max_pool3d_with_indices_backward(batch)
