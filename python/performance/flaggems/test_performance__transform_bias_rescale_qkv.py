from pathlib import Path
import sys
import triton.language as tl
import triton
import torch
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _transform_bias_rescale_qkv_kernel(
    qkv_ptr,
    bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    batch,
    seq_len,
    num_heads,
    head_dim,
    scale_factor,
    stride_qkv_b,
    stride_qkv_s,
    stride_qkv_d,
    stride_out_b,
    stride_out_h,
    stride_out_s,
    stride_out_d,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles BLOCK_SIZE elements
    pid = tl.program_id(0)

    total_elements = batch * num_heads * seq_len * head_dim

    # Compute indices for this block
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    # Decode linear index to [batch, head, seq, head_dim]
    head_dim_idx = offsets % head_dim
    temp = offsets // head_dim
    seq_idx = temp % seq_len
    temp = temp // seq_len
    head_idx = temp % num_heads
    batch_idx = temp // num_heads

    hidden_dim = num_heads * head_dim

    # Calculate input offsets for Q, K, V
    base_offset = batch_idx * stride_qkv_b + seq_idx * stride_qkv_s
    head_offset = head_idx * head_dim + head_dim_idx

    # Load and process Q
    q_input_offset = base_offset + (0 * hidden_dim + head_offset) * stride_qkv_d
    q_bias_offset = 0 * hidden_dim + head_offset
    q_val = tl.load(qkv_ptr + q_input_offset, mask=mask, other=0.0)
    q_bias_val = tl.load(bias_ptr + q_bias_offset, mask=mask, other=0.0)
    q_result = (q_val + q_bias_val) * scale_factor

    # Store Q
    q_output_offset = (
        batch_idx * stride_out_b
        + head_idx * stride_out_h
        + seq_idx * stride_out_s
        + head_dim_idx * stride_out_d
    )
    tl.store(q_ptr + q_output_offset, q_result, mask=mask)

    # Load and process K
    k_input_offset = base_offset + (1 * hidden_dim + head_offset) * stride_qkv_d
    k_bias_offset = 1 * hidden_dim + head_offset
    k_val = tl.load(qkv_ptr + k_input_offset, mask=mask, other=0.0)
    k_bias_val = tl.load(bias_ptr + k_bias_offset, mask=mask, other=0.0)
    k_result = k_val + k_bias_val

    # Store K
    k_output_offset = (
        batch_idx * stride_out_b
        + head_idx * stride_out_h
        + seq_idx * stride_out_s
        + head_dim_idx * stride_out_d
    )
    tl.store(k_ptr + k_output_offset, k_result, mask=mask)

    # Load and process V
    v_input_offset = base_offset + (2 * hidden_dim + head_offset) * stride_qkv_d
    v_bias_offset = 2 * hidden_dim + head_offset
    v_val = tl.load(qkv_ptr + v_input_offset, mask=mask, other=0.0)
    v_bias_val = tl.load(bias_ptr + v_bias_offset, mask=mask, other=0.0)
    v_result = v_val + v_bias_val

    # Store V
    v_output_offset = (
        batch_idx * stride_out_b
        + head_idx * stride_out_h
        + seq_idx * stride_out_s
        + head_dim_idx * stride_out_d
    )
    tl.store(v_ptr + v_output_offset, v_result, mask=mask)


_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


def _can_use_triton(dst, src):
    if dst.layout != torch.strided or src.layout != torch.strided:
        return False
    if dst.device != src.device:
        return False
    if dst.is_quantized or src.is_quantized:
        return False
    if src.is_complex() or dst.is_complex():
        return False
    return True


def _expand_like(src, target_shape):
    if src.shape == target_shape:
        return src
    return src.expand(target_shape)


@triton.jit
def copy_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x, mask=mask)


def copy_(
    dst: torch.Tensor,
    src: torch.Tensor,
    non_blocking: bool = False,
):
    if isinstance(src, (int, float, bool)):
        src = torch.tensor(src, device=dst.device)
    elif not isinstance(src, torch.Tensor):
        raise TypeError("unsupport src type for copy_: ", type(src))

    if dst._is_zerotensor():
        raise RuntimeError("ZeroTensors are immutable. Call clone() before copy_.")
    if src._is_zerotensor():
        return dst.zero_()

    if torch._C._is_alias_of(dst, src):
        # Align with PyTorch: if metadata fully matches, this is a no-op.
        if (
            dst.storage_offset() == src.storage_offset()
            and dst.stride() == src.stride()
            and dst.size() == src.size()
            and dst.dtype == src.dtype
            and dst.device == src.device
            and dst.is_conj() == src.is_conj()
            and dst.is_neg() == src.is_neg()
        ):
            return dst
        # Otherwise defer to PyTorch for well-defined semantics on overlapping writes.
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if src.numel() > 2**31 - 1 or dst.numel() > 2**31 - 1:
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if not _can_use_triton(dst, src):
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    if dst.numel() == 0:
        # Respect PyTorch behaviour: empty tensors should still validate broadcast.
        return torch.ops.aten.copy_.default.redispatch(
            _FALLBACK_KEYSET, dst, src, non_blocking
        )

    try:
        broadcast_shape = torch.broadcast_shapes(dst.shape, src.shape)
    except RuntimeError as exc:
        raise RuntimeError(str(exc)) from exc

    if torch.Size(broadcast_shape) != dst.shape:
        raise RuntimeError(
            f"The broadcast shape {broadcast_shape} does not match "
            f"destination shape {tuple(dst.shape)}"
        )

    expanded_src = _expand_like(src, dst.shape)
    expanded_src = expanded_src.contiguous()
    dst_contig = dst.contiguous() if not dst.is_contiguous() else dst

    n_elements = dst_contig.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    copy_kernel[grid](expanded_src, dst_contig, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    if dst_contig.data_ptr() != dst.data_ptr():
        dst.copy_(dst_contig)
    return dst


def contiguous(inp, memory_format=torch.contiguous_format):
    assert memory_format == torch.contiguous_format
    if inp.is_contiguous(memory_format=memory_format):
        return inp
    out = torch.empty_like(inp, memory_format=memory_format)
    return copy_(out, inp)


logger = logging.getLogger(__name__)


def _transform_bias_rescale_qkv(qkv, qkv_bias, num_heads):
    """Transform QKV tensor with bias addition and query rescaling.

    Args:
        qkv: Input tensor of shape [batch, seq_len, 3 * hidden_dim]
        qkv_bias: Bias tensor of shape [3 * hidden_dim]
        num_heads: Number of attention heads

    Returns:
        Tuple of (q, k, v) tensors, each with shape
        [batch, num_heads, seq_len, head_dim] where q is scaled by
        1/sqrt(head_dim)
    """
    logger.debug("GEMS _TRANSFORM_BIAS_RESCALE_QKV")

    # The kernel reads the bias with a unit stride, so a non-contiguous bias
    # would silently produce garbage. Route it through the FlagGems
    # contiguous op to guarantee the layout the kernel assumes.
    qkv_bias = contiguous(qkv_bias)

    batch, seq_len, total_dim = qkv.shape
    hidden_dim = total_dim // 3
    if hidden_dim % num_heads != 0:
        raise RuntimeError(
            f"Expected hidden_dim % num_heads == 0, got hidden_dim="
            f"{hidden_dim} and num_heads={num_heads}"
        )
    head_dim = hidden_dim // num_heads

    # Create output tensors
    q = torch.empty(
        (batch, num_heads, seq_len, head_dim),
        dtype=qkv.dtype,
        device=qkv.device,
    )
    k = torch.empty(
        (batch, num_heads, seq_len, head_dim),
        dtype=qkv.dtype,
        device=qkv.device,
    )
    v = torch.empty(
        (batch, num_heads, seq_len, head_dim),
        dtype=qkv.dtype,
        device=qkv.device,
    )

    # Calculate scaling factor for queries
    scale_factor = 1.0 / (head_dim**0.5)

    # Launch kernel
    total_elements = batch * num_heads * seq_len * head_dim

    def grid(meta):
        return (triton.cdiv(total_elements, meta["BLOCK_SIZE"]),)

    _transform_bias_rescale_qkv_kernel[grid](
        qkv,
        qkv_bias,
        q,
        k,
        v,
        batch,
        seq_len,
        num_heads,
        head_dim,
        scale_factor,
        qkv.stride(0),
        qkv.stride(1),
        qkv.stride(2),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        BLOCK_SIZE=1024,
    )

    return q, k, v


def bench__transform_bias_rescale_qkv(scale):
    torch.manual_seed(99)
    qkv = torch.randn(5 * scale, 2, 24).transpose(0, 1)
    bias = torch.randn(48 * scale)[::2]
    return benchmark.compare_providers(
        f"_transform_bias_rescale_qkv(scale={scale})",
        {
            "torch": lambda: torch.ops.aten._transform_bias_rescale_qkv(qkv, bias, 4),
            "triton-riscv": lambda: _transform_bias_rescale_qkv(qkv, bias, 4),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for scale in [435681, 566385, 718873]:
        bench__transform_bias_rescale_qkv(scale)
