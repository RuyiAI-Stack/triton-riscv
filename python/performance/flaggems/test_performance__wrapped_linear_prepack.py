"""FlagGems CPU benchmark for _wrapped_linear_prepack; extracted from _wrapped_linear_prepack."""

import sys
from pathlib import Path
import logging
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


_HEADER_BYTES = 16


logger = logging.getLogger(__name__)


@triton.jit
def _wrapped_linear_prepack_empty_kernel(
    weight_scale,
    weight_zero_point,
    bias,
    metadata,
    packed_bias,
    N,
    stride_bias,
    PACK_MAGIC: tl.constexpr,
    PACK_VERSION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    bias_mask = offsets < N
    bias_values = tl.load(bias + offsets * stride_bias, mask=bias_mask, other=0.0).to(
        tl.float32
    )
    tl.store(packed_bias + offsets, bias_values, mask=bias_mask)

    scale = tl.load(weight_scale).to(tl.float32)
    zero_point = tl.load(weight_zero_point).to(tl.float32)
    metadata_values = tl.where(
        offsets == 0,
        scale,
        tl.where(
            offsets == 1,
            zero_point,
            tl.where(offsets == 2, PACK_MAGIC, PACK_VERSION),
        ),
    )
    tl.store(metadata + offsets, metadata_values, mask=offsets < 4)


_PACK_MAGIC = 260821.0


_PACK_VERSION = 1.0


@triton.jit
def _round_half_to_even(x):
    floor_x = tl.floor(x)
    fraction = x - floor_x
    floor_is_even = (floor_x % 2.0) == 0.0
    return tl.where(
        fraction > 0.5,
        floor_x + 1.0,
        tl.where((fraction < 0.5) | floor_is_even, floor_x, floor_x + 1.0),
    )


@triton.jit
def _wrapped_linear_prepack_kernel(
    weight,
    weight_scale,
    weight_zero_point,
    bias,
    metadata,
    packed_bias,
    packed_weight,
    N,
    K,
    stride_wn,
    stride_wk,
    stride_bias,
    PACK_MAGIC: tl.constexpr,
    PACK_VERSION: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    weight_mask = offsets < N * K
    rows = offsets // K
    cols = offsets % K

    scale = tl.load(weight_scale).to(tl.float32)
    zero_point = tl.load(weight_zero_point).to(tl.float32)
    values = tl.load(
        weight + rows * stride_wn + cols * stride_wk,
        mask=weight_mask,
        other=0.0,
    ).to(tl.float32)
    quantized = _round_half_to_even(values / scale) + zero_point
    quantized = tl.minimum(tl.maximum(quantized, -128.0), 127.0)
    tl.store(packed_weight + offsets, quantized.to(tl.int8), mask=weight_mask)

    bias_mask = offsets < N
    bias_values = tl.load(bias + offsets * stride_bias, mask=bias_mask, other=0.0).to(
        tl.float32
    )
    tl.store(packed_bias + offsets, bias_values, mask=bias_mask)

    metadata_mask = offsets < 4
    metadata_values = tl.where(
        offsets == 0,
        scale,
        tl.where(
            offsets == 1,
            zero_point,
            tl.where(offsets == 2, PACK_MAGIC, PACK_VERSION),
        ),
    )
    tl.store(metadata + offsets, metadata_values, mask=metadata_mask)


def _wrapped_linear_prepack(weight, weight_scale, weight_zero_point, bias):
    logger.debug("GEMS _WRAPPED_LINEAR_PREPACK")
    if weight.dtype != torch.float32:
        raise RuntimeError(f"Quantize only works on Float Tensor, got {weight.dtype}")
    if weight.ndim != 2:
        raise RuntimeError("fbgemm weight packing only packs matrices not vectors.")
    N, K = weight.shape
    if weight_scale.numel() != 1 or weight_zero_point.numel() != 1:
        raise RuntimeError("weight scale and zero point must contain one element")
    if bias.dtype != torch.float32 or bias.ndim != 1 or bias.numel() != N:
        raise RuntimeError("bias must be a float32 vector with out_channel elements")
    if not (
        weight.device == weight_scale.device == weight_zero_point.device == bias.device
    ):
        raise RuntimeError("all prepack inputs must be on the same device")

    packed_numel = _HEADER_BYTES + 4 * N + N * K
    packed = torch.empty(packed_numel, dtype=torch.uint8, device=weight.device)
    metadata = packed[:_HEADER_BYTES].view(torch.float32)
    bias_end = _HEADER_BYTES + 4 * N
    packed_bias = packed[_HEADER_BYTES:bias_end].view(torch.float32)
    quantized_weight = packed[bias_end:].view(torch.int8)

    block_size = 1024
    if N == 0 or K == 0:
        grid = (triton.cdiv(max(N, 4), block_size),)
        _wrapped_linear_prepack_empty_kernel[grid](
            weight_scale,
            weight_zero_point,
            bias,
            metadata,
            packed_bias,
            N,
            bias.stride(0),
            PACK_MAGIC=_PACK_MAGIC,
            PACK_VERSION=_PACK_VERSION,
            BLOCK_SIZE=block_size,
        )
    else:
        grid = (triton.cdiv(max(N * K, N), block_size),)
        _wrapped_linear_prepack_kernel[grid](
            weight,
            weight_scale,
            weight_zero_point,
            bias,
            metadata,
            packed_bias,
            quantized_weight,
            N,
            K,
            weight.stride(0),
            weight.stride(1),
            bias.stride(0),
            PACK_MAGIC=_PACK_MAGIC,
            PACK_VERSION=_PACK_VERSION,
            BLOCK_SIZE=block_size,
        )
    return packed


def _pack_weight(weight, bias, weight_scale, weight_zero_point, n, k):
    """Build the FlagGems linear packing: 16-byte fp32 metadata header
    [scale, zero_point, magic, version], then the fp32 bias, then the int8
    quantized weight rows."""
    quantized = (torch.round(weight / weight_scale) + float(weight_zero_point)).clamp(
        -128, 127
    )
    packed = torch.empty(16 + 4 * n + n * k, dtype=torch.uint8)
    packed[:16].view(torch.float32).copy_(
        torch.tensor(
            [
                float(weight_scale),
                float(weight_zero_point),
                _PACK_MAGIC,
                _PACK_VERSION,
            ],
            dtype=torch.float32,
        )
    )
    packed[16 : 16 + 4 * n].view(torch.float32).copy_(bias)
    packed[16 + 4 * n :].view(torch.int8).copy_(quantized.to(torch.int8).reshape(-1))
    return packed


def _make_qparams():
    return (
        torch.tensor(0.05),
        torch.tensor(127),
        torch.tensor(0.03125),
        torch.tensor(-3),
        torch.tensor(0.08),
        torch.tensor(121),
    )


def _apply_payload(inp, packed, n, k, in_s, in_zp, out_s, out_zp, limit=None):
    # Decode the portable FlagGems layout built by the independent torch
    # reference. FBGEMM's native prepack returns its own opaque handle.
    weight_scale, weight_zero = packed[:16].view(torch.float32)[:2]
    bias = packed[16 : 16 + 4 * n].view(torch.float32)
    weight = packed[16 + 4 * n :].view(torch.int8).reshape(n, k)
    if limit is not None:
        bias = bias[:limit]
        weight = weight[:limit]
    xq = (torch.round(inp / in_s) + in_zp).clamp_(0, 255)
    acc = (xq - in_zp) @ (weight.float() - weight_zero).T
    real = acc * in_s * weight_scale + bias
    q = (torch.round(real / out_s) + out_zp).clamp_(0, 255)
    return (q - out_zp) * out_s


def bench__wrapped_linear_prepack(n, k):
    in_s, in_zp, w_s, w_zp, out_s, out_zp = _make_qparams()
    weight = torch.randn(n, k, dtype=torch.float32)
    bias = torch.randn(n, dtype=torch.float32)
    probe = torch.linspace(-0.4, 0.4, k).reshape(1, k)
    try:
        torch.ops.aten._wrapped_linear_prepack(
            weight[:1, :1].contiguous(), w_s, w_zp, bias[:1]
        )
        native = True
    except RuntimeError as error:
        if "FBGEMM" not in str(error) and not isinstance(error, NotImplementedError):
            raise
        native = False

    def torch_forward():
        if native:
            return torch.ops.aten._wrapped_linear_prepack(weight, w_s, w_zp, bias)
        return _pack_weight(weight, bias, w_s, w_zp, n, k)

    def check_packing(actual, expected):
        reference = _pack_weight(weight, bias, w_s, w_zp, n, k) if native else expected
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        if native:
            native_out = torch.ops.aten._wrapped_quantized_linear_prepacked(
                probe, in_s, in_zp, expected, out_s, out_zp, n
            )
            decoded = _apply_payload(probe, actual, n, k, in_s, in_zp, out_s, out_zp)
            torch.testing.assert_close(
                decoded, native_out, rtol=0, atol=float(out_s) * 1.01
            )

    benchmark.compare_providers(
        f"_wrapped_linear_prepack(n={n}, k={k})",
        {
            "torch": lambda: torch_forward(),
            "triton-riscv": lambda: _wrapped_linear_prepack(weight, w_s, w_zp, bias),
        },
        check=check_packing,
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (16384, 8192),
        (8192, 20480),
        (12288, 16384),
    ]:
        bench__wrapped_linear_prepack(*shape)
