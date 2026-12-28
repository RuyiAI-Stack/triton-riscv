from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

import torch
import triton
import triton.language as tl

FP8_DTYPES = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, name)
)


@triton.jit
def _scaled_mm_fp8_kernel(
    A,
    B,
    SA,
    SB,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    ROW_A: tl.constexpr,
    ROW_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_FP8: tl.constexpr = False,
    ACC_LIMIT: tl.constexpr = 0,
):
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        kk = start * BLOCK_K + k
        a = tl.load(
            A + m[:, None] * AM + kk[None, :] * AK,
            (m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + kk[:, None] * BK + n[None, :] * BN,
            (kk[:, None] < K) & (n[None, :] < N),
            other=0.0,
        )
        # Every finite E4M3/E5M2 value is exactly representable in FP16.
        # This also supports mixed encodings without native FP8 dot instructions.
        if DIRECT_FP8:
            acc = tl.dot(a, b, acc, max_num_imprecise_acc=ACC_LIMIT)
        else:
            acc = tl.dot(a.to(tl.float16), b.to(tl.float16), acc)
    if ROW_A:
        sa = tl.load(SA + m, m < M, other=0.0)
    else:
        sa = tl.full((BLOCK_M,), tl.load(SA), tl.float32)
    if ROW_B:
        sb = tl.load(SB + n, n < N, other=0.0)
    else:
        sb = tl.full((BLOCK_N,), tl.load(SB), tl.float32)
    acc = acc * sa[:, None] * sb[None, :]
    if HAS_BIAS and K > 0:
        acc += tl.load(Bias + n, n < N, other=0.0)[None, :].to(tl.float32)
    tl.store(
        C + m[:, None] * CM + n[None, :] * CN, acc, (m[:, None] < M) & (n[None, :] < N)
    )


# The kernel is inlined from flag_gems.fused.cutlass_scaled_mm (upstream
# imports it under this name); keep the module attribute the tests spy on.
scaled_mm_kernel = _scaled_mm_fp8_kernel


def _check_inputs(self, mat2):
    if self.ndim != 2 or mat2.ndim != 2:
        raise RuntimeError("mat1 and mat2 must be matrices")
    if self.shape[1] != mat2.shape[0]:
        raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")
    if self.device != mat2.device:
        raise RuntimeError("mat1 and mat2 must be on the same device")
    if self.dtype not in FP8_DTYPES or mat2.dtype not in FP8_DTYPES:
        raise RuntimeError("mat1 and mat2 must be Float8 matrices")


def _resolve_out_dtype(self, out_dtype, out=None):
    dtype = (
        out_dtype
        if out_dtype is not None
        else (out.dtype if out is not None else self.dtype)
    )
    if dtype not in (*FP8_DTYPES, torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError("out_dtype must be Float8, Float16, BFloat16 or Float32")
    if out is not None and out.dtype != dtype:
        raise RuntimeError("out_dtype must match output matrix type")
    return dtype


def _normalize_scale(scale, expected_size, *, is_left_scale):
    name = "scale_a" if is_left_scale else "scale_b"
    if scale.dtype != torch.float32:
        raise RuntimeError(f"{name} must be Float32")
    if scale.numel() == 1:
        return scale if scale.ndim == 1 else scale.reshape(1), False
    shape = (expected_size, 1) if is_left_scale else (1, expected_size)
    if scale.shape != shape or not scale.is_contiguous():
        raise RuntimeError(
            f"{name} must be a scalar or a contiguous tensor of shape {shape}"
        )
    return scale.reshape(expected_size), True


def _normalize_bias(bias, cols):
    if bias is not None:
        if bias.numel() != cols:
            raise RuntimeError(f"Bias must be size {cols}")
        if bias.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError("Bias must be BFloat16 or Half")
        if bias.ndim != 1:
            bias = bias.reshape(cols)
        bias = bias.contiguous()
    return bias


def _prepare_scaled_mm(
    self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
):
    _check_inputs(self, mat2)
    M, K = self.shape
    N = mat2.shape[1]
    output_dtype = _resolve_out_dtype(self, out_dtype, out)
    for tensor in (scale_a, scale_b, bias, scale_result, out):
        if tensor is not None and tensor.device != self.device:
            raise RuntimeError("All tensors must be on the same device")
    scale_a, row_a = _normalize_scale(scale_a, M, is_left_scale=True)
    scale_b, row_b = _normalize_scale(scale_b, N, is_left_scale=False)
    bias = _normalize_bias(bias, N)
    if bias is not None:
        if output_dtype == torch.float32:
            raise RuntimeError("Bias is not supported when out_dtype is set to Float32")
        if (
            output_dtype in (torch.float16, torch.bfloat16)
            and bias.dtype != output_dtype
        ):
            raise RuntimeError("Bias dtype must match output dtype")
    if scale_result is not None and (
        scale_result.numel() != 1 or scale_result.dtype != torch.float32
    ):
        raise RuntimeError("scale_result must be a float scalar")
    if out is None:
        out = torch.empty((M, N), dtype=output_dtype, device=self.device)
    elif out.shape != (M, N):
        out.resize_(M, N)
    return scale_a, scale_b, bias, out, row_a, row_b


def _scaled_mm_impl(self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out):
    scale_a, scale_b, bias, out, row_a, row_b = _prepare_scaled_mm(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    )
    M, K = self.shape
    N = mat2.shape[1]
    if M == 0 or N == 0:
        return out
    # The CPU backend only accepts e4m3 (fp8e4nv) pointers; e5m2 operands are
    # dequantized to fp16 on the host first. This is value-exact (every finite
    # e5m2 encoding is representable in fp16) and matches the kernel's own
    # fp16 staging of the dot operands.
    if self.dtype == torch.float8_e5m2:
        self = self.to(torch.float16)
    if mat2.dtype == torch.float8_e5m2:
        mat2 = mat2.to(torch.float16)
    bm, bn, bk = (32, 64, 32)
    scaled_mm_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
        self,
        mat2,
        scale_a,
        scale_b,
        bias,
        out,
        M,
        N,
        K,
        *self.stride(),
        *mat2.stride(),
        *out.stride(),
        row_a,
        row_b,
        bias is not None,
        bm,
        bn,
        bk,
        False,
    )
    return out


def scaled_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    # Match ATen GPU semantics: scale_result and the fast accumulation hint
    # do not change the mathematical result in this implementation.
    return _scaled_mm_impl(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, None
    )


def scaled_mm_out(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    return _scaled_mm_impl(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    )


def _fp8(shape, dtype=torch.float8_e4m3fn):
    return (torch.randn(shape, dtype=torch.float32) * 0.25).to(dtype)


def _mat2_colmajor(k, n, dtype=torch.float8_e4m3fn):
    return (torch.randn((n, k), dtype=torch.float32) * 0.25).to(dtype).t()


def bench_scaled_mm(N):
    torch.manual_seed(99)
    M = 32
    K = 64
    a = _fp8((M, K))
    b = _mat2_colmajor(K, N)
    scale_a = torch.tensor(0.75)
    scale_b = torch.tensor(1.25)
    return benchmark.compare_providers(
        f"scaled_mm(N={N})",
        {
            "torch": lambda: torch._scaled_mm(
                a, b, scale_a, scale_b, out_dtype=torch.float32
            ),
            "triton-riscv": lambda: scaled_mm(
                a, b, scale_a, scale_b, out_dtype=torch.float32
            ),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for N in [7595, 9721, 12379]:
        bench_scaled_mm(N)
