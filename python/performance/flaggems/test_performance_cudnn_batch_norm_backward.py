from pathlib import Path
import sys
from torch import Tensor
import torch
import triton
import triton.language as tl
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def batch_norm_grads(grad, x, mean, inv, w):
    axes = (0, 2)
    centered = x - mean[None, :, None]
    sumdy = grad.sum(axes)
    sumdx = (grad * centered).sum(axes)
    dx = (
        w[None, :, None]
        * inv[None, :, None]
        * (
            grad
            - (
                sumdy[None, :, None]
                + centered * inv[None, :, None] ** 2 * sumdx[None, :, None]
            )
            / (x.numel() // x.shape[1])
        )
    )
    return dx, sumdx * inv, sumdy


def _validate_backward(input, grad_output, weight, save_mean, save_var):
    if input.ndim < 2 or input.ndim > 5 or input.numel() == 0:
        raise RuntimeError(
            "cudnn_batch_norm_backward requires a nonempty rank 2 through 5 input"
        )
    if (
        grad_output.shape != input.shape
        or grad_output.dtype != input.dtype
        or grad_output.device != input.device
    ):
        raise RuntimeError("grad_output must match input shape, dtype and device")
    param_dtype = torch.float32 if input.dtype == torch.float16 else input.dtype
    if input.dtype not in (torch.float16, torch.float32, torch.float64):
        raise RuntimeError("unsupported cudnn_batch_norm_backward input dtype")
    for t in (weight, save_mean, save_var):
        if (
            t is None
            or t.numel() != input.shape[1]
            or t.dtype != param_dtype
            or (t.device != input.device)
            or (not t.is_contiguous())
        ):
            raise RuntimeError(
                "weight and saved statistics must be contiguous C-element tensors with the parameter dtype"
            )


def get_heuristic_config(name):
    if name == "gather_block_quantized":
        return {
            "BLOCK_SIZE_N": lambda a: min(256, triton.next_power_of_2(max(1, a["N"])))
        }
    if name == "upsample_nearest3d":
        return {
            "SAME_D": lambda a: a["OD"] == a["ID"],
            "SAME_H": lambda a: a["OH"] == a["IH"],
            "SAME_W": lambda a: a["OW"] == a["IW"],
            "USE_INT32_IDX": lambda a: (
                a["N"] * a["C"] * a["OD"] * a["OH"] * a["OW"] <= 2**31 - 1
            ),
        }
    if name != "batch_norm":
        raise KeyError(name)
    return {
        "BLOCK_M": lambda args: min(32, triton.next_power_of_2(args["batch_dim"])),
        "BLOCK_N": lambda args: min(256, triton.next_power_of_2(args["spatial_dim"])),
    }


def _backward_heuristics():
    heuristics = dict(get_heuristic_config("batch_norm"))
    if "cpu" == "ascend":
        heuristics["BLOCK_M"] = lambda args: min(
            8, triton.next_power_of_2(args["batch_dim"])
        )
        heuristics["BLOCK_N"] = lambda args: min(
            triton.next_power_of_2(args["spatial_dim"]),
            max(1, 256 // min(8, triton.next_power_of_2(args["batch_dim"]))),
        )
    return heuristics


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
    configs=[triton.Config({}, num_warps=1)], key=["batch_dim", "spatial_dim"]
)
@triton.heuristics(_backward_heuristics())
@triton.jit
def cudnn_batch_norm_backward_kernel(
    grad_output_pointer,
    input_pointer,
    weight_pointer,
    mean_pointer,
    var_pointer,
    input_grad_pointer,
    weight_grad_pointer,
    bias_grad_pointer,
    batch_dim,
    spatial_dim,
    grad_output_batch_stride,
    grad_output_feat_stride,
    grad_output_spatial_stride,
    input_batch_stride,
    input_feat_stride,
    input_spatial_stride,
    input_grad_batch_stride,
    input_grad_feat_stride,
    input_grad_spatial_stride,
    eps,
    input_grad_mask: tl.constexpr,
    weight_grad_mask: tl.constexpr,
    bias_grad_mask: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    feat_pid = tl.program_id(axis=0)
    acc: tl.constexpr = (
        tl.float64 if input_pointer.dtype.element_ty == tl.float64 else tl.float32
    )
    mean = tl.load(feat_pid + mean_pointer).to(acc)
    inv_std = tl.load(feat_pid + var_pointer).to(acc)
    term1 = tl.zeros([BLOCK_M, BLOCK_N], dtype=acc)
    term2 = tl.zeros([BLOCK_M, BLOCK_N], dtype=acc)
    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim
            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim
            curr_grad_output_pointer = (
                grad_output_pointer
                + grad_output_feat_stride * feat_pid
                + grad_output_batch_stride * batch_offset[:, None]
                + grad_output_spatial_stride * spatial_offset[None, :]
            )
            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            mask = batch_mask[:, None] & spatial_mask[None, :]
            curr_input = tl.load(curr_input_pointer, mask=mask, other=0).to(acc)
            curr_norm = (curr_input - mean) * inv_std
            curr_grad_output = tl.load(curr_grad_output_pointer, mask=mask, other=0).to(
                acc
            )
            term1 += tl.where(mask, curr_norm * curr_grad_output, 0)
            term2 += curr_grad_output
    term1 = tl.sum(term1)
    term2 = tl.sum(term2)
    if weight_grad_mask:
        tl.store(feat_pid + weight_grad_pointer, term1)
    if bias_grad_mask:
        tl.store(feat_pid + bias_grad_pointer, term2)
    if not input_grad_mask:
        return
    weight = tl.load(feat_pid + weight_pointer).to(acc)
    count = batch_dim * spatial_dim
    for m_step in range(0, tl.cdiv(batch_dim, BLOCK_M)):
        for n_step in range(0, tl.cdiv(spatial_dim, BLOCK_N)):
            batch_offset = m_step * BLOCK_M + tl.arange(0, BLOCK_M)
            batch_mask = batch_offset < batch_dim
            spatial_offset = n_step * BLOCK_N + tl.arange(0, BLOCK_N)
            spatial_mask = spatial_offset < spatial_dim
            curr_grad_output_pointer = (
                grad_output_pointer
                + grad_output_feat_stride * feat_pid
                + grad_output_batch_stride * batch_offset[:, None]
                + grad_output_spatial_stride * spatial_offset[None, :]
            )
            curr_input_pointer = (
                input_pointer
                + input_feat_stride * feat_pid
                + input_batch_stride * batch_offset[:, None]
                + input_spatial_stride * spatial_offset[None, :]
            )
            curr_input_grad_pointer = (
                input_grad_pointer
                + input_grad_feat_stride * feat_pid
                + input_grad_batch_stride * batch_offset[:, None]
                + input_grad_spatial_stride * spatial_offset[None, :]
            )
            curr_input = tl.load(
                curr_input_pointer, mask=batch_mask[:, None] & spatial_mask[None, :]
            ).to(acc)
            curr_norm = (curr_input - mean) * inv_std
            curr_grad_output = tl.load(
                curr_grad_output_pointer,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            ).to(acc)
            curr_input_grad = (
                inv_std
                * weight
                * (curr_grad_output - (term1 * curr_norm + term2) / count)
            )
            tl.store(
                curr_input_grad_pointer,
                curr_input_grad,
                mask=batch_mask[:, None] & spatial_mask[None, :],
            )


logger = logging.getLogger(__name__)


def make_3d_for_bn(input: Tensor) -> Tensor:
    """
    Converts the input to a 3D view for batch normalization.

    Args:
        input: Input to render 3D.

    Returns:
        Input's 3D view.
    """
    if input.ndim == 2:
        input = input.unsqueeze(-1)
    elif input.ndim >= 4:
        input = input.flatten(2, -1)
    return input


def cudnn_batch_norm_backward(
    input: Tensor,
    grad_output: Tensor,
    weight: Tensor,
    running_mean: Tensor = None,
    running_var: Tensor = None,
    save_mean: Tensor = None,
    save_var: Tensor = None,
    epsilon: float = 1e-05,
    reserveSpace: Tensor = None,
):
    logger.debug("GEMS CUDNN_BATCH_NORM_BACKWARD")
    _validate_backward(input, grad_output, weight, save_mean, save_var)
    input_3d = make_3d_for_bn(input)
    grad_output_3d = make_3d_for_bn(grad_output)
    batch_dim, feat_dim, spatial_dim = input_3d.shape
    input_grad = torch.empty_like(input_3d)
    weight_grad = torch.empty_like(weight)
    bias_grad = torch.empty_like(weight)
    cudnn_batch_norm_backward_kernel[feat_dim,](
        grad_output_3d,
        input_3d,
        weight,
        save_mean,
        save_var,
        input_grad,
        weight_grad,
        bias_grad,
        batch_dim,
        spatial_dim,
        *grad_output_3d.stride(),
        *input_3d.stride(),
        *input_grad.stride(),
        epsilon,
        True,
        True,
        True,
    )
    return (input_grad.view_as(input), weight_grad, bias_grad)


def bench_cudnn_batch_norm_backward(channels):
    torch.manual_seed(99)
    x = torch.randn(16, channels, 64, dtype=torch.float64)
    g = torch.randn_like(x)
    w = torch.randn(channels, dtype=x.dtype)
    rm = torch.randn_like(w)
    rv = torch.rand_like(w) + 0.5
    mean = x.mean((0, 2))
    inv = torch.rsqrt(x.var((0, 2), unbiased=False) + 1e-5)
    return benchmark.compare_providers(
        f"cudnn_batch_norm_backward(channels={channels})",
        {
            "torch": lambda: batch_norm_grads(g, x, mean, inv, w),
            "triton-riscv": lambda: cudnn_batch_norm_backward(
                x, g, w, rm, rv, mean, inv, 1e-5
            ),
        },
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for channels in [16384, 24576, 32768]:
        bench_cudnn_batch_norm_backward(channels)
