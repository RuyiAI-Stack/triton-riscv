"""FlagGems CPU benchmark for _sparse_sum; extracted from _sparse_sum."""

import sys
from pathlib import Path
import torch
import triton.language as tl
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


def _check_coo(self, op_name):
    if self.layout != torch.sparse_coo:
        raise RuntimeError(
            f"{op_name}: expected a sparse COO tensor, but got layout {self.layout}"
        )


_ACC_F32_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


ACC_I64 = tl.constexpr(2)


ACC_F32 = tl.constexpr(0)


ACC_F64 = tl.constexpr(1)


def _acc_mode(dtype):
    """Return ``(mode, accumulator_dtype)`` used to fold values of ``dtype``.

    Complex dtypes are never folded through these modes: the caller reduces
    their real and imaginary lanes as independent floats (Triton cannot
    address complex pointers), so the complex branch only names the lane
    dtype.
    """
    if dtype in _ACC_F32_DTYPES:
        return ACC_F32, torch.float32
    if dtype == torch.float64:
        return ACC_F64, torch.float64
    if dtype.is_complex:
        comp = torch.float64 if dtype == torch.complex128 else torch.float32
        return (ACC_F64 if comp == torch.float64 else ACC_F32), comp
    return ACC_I64, torch.int64


_INT_RESULT_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.bool,
}


def _sum_result_dtype(dtype, out_dtype):
    """Result dtype of ``values.sum(out_dtype)`` for the given value dtype."""
    if out_dtype is not None:
        return out_dtype
    if dtype in _INT_RESULT_DTYPES:
        return torch.int64
    return dtype


@triton.jit
def _ssum_stage1(val_ptr, mid_ptr, n, BLOCK: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    val = tl.load(val_ptr + offs, mask=mask, other=0)
    if MODE == ACC_F32:
        val = val.to(tl.float32)
    elif MODE == ACC_I64:
        val = val.to(tl.int64)
    tl.store(mid_ptr + pid, tl.sum(val, axis=0))


@triton.jit
def _ssum_stage2(mid_ptr, out_ptr, n, BLOCK: tl.constexpr, MODE: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    val = tl.load(mid_ptr + offs, mask=mask, other=0)
    if MODE == ACC_F32:
        val = val.to(tl.float32)
    elif MODE == ACC_I64:
        val = val.to(tl.int64)
    tl.store(out_ptr, tl.sum(val, axis=0))


def _reduce_values(values, out_dtype):
    """``values.sum(out_dtype)`` over the whole value buffer.

    The accumulator follows the REQUESTED dtype when one is given: aten sums
    in the requested dtype, so [1e8, 1, -1e8] with dtype=float64 must yield
    1.0, not 0.0 (which an fp32 accumulator produces).
    """
    values = values.contiguous()
    if out_dtype is not None and values.dtype != out_dtype:
        values = values.to(out_dtype)
    acc_source = out_dtype if out_dtype is not None else values.dtype
    if acc_source.is_complex:
        # Complex sum = separate sums of the real and imag lanes (Triton
        # cannot take complex pointers). Tensor.view(real_dtype) reinterprets
        # the buffer as interleaved (re, im) pairs, and the reduced pair is
        # folded back with a complex dtype view; no torch compute API is
        # involved.
        comp = torch.float64 if acc_source == torch.complex128 else torch.float32
        complex_dtype = torch.complex128 if comp is torch.float64 else torch.complex64
        lanes = values.view(comp).reshape(-1, 2)
        real = _reduce_values(lanes[:, 0].contiguous(), comp)
        imag = _reduce_values(lanes[:, 1].contiguous(), comp)
        pair = torch.empty(2, dtype=comp, device=values.device)
        pair[0].copy_(real)
        pair[1].copy_(imag)
        return pair.view(complex_dtype).squeeze(0)
    mode, acc_dtype = _acc_mode(acc_source)
    total = _sum_result_dtype(values.dtype, out_dtype)
    num = values.numel()
    device = values.device
    if num == 0:
        out = torch.zeros((), dtype=acc_dtype, device=device)
    else:
        # Two-stage reduction: 1024 elements per program keeps the
        # partial-sum buffer (num / 1024) small enough for stage 2.
        block = 1024
        mid_num = triton.cdiv(num, block)
        mid = torch.empty(mid_num, dtype=acc_dtype, device=device)
        _ssum_stage1[(mid_num,)](values, mid, num, BLOCK=block, MODE=mode)
        out = torch.empty((), dtype=acc_dtype, device=device)
        _ssum_stage2[(1,)](
            mid, out, mid_num, BLOCK=triton.next_power_of_2(mid_num), MODE=mode
        )
    return out.to(total)


def _sparse_sum(self):
    _check_coo(self, "_sparse_sum")
    return _reduce_values(self.coalesce()._values(), None)


def bench__sparse_sum(rows, cols, entries):
    indices = torch.stack(
        (torch.randint(rows, (entries,)), torch.randint(cols, (entries,)))
    )
    values = torch.randint(-3, 4, (entries,), dtype=torch.float32)
    x = torch.sparse_coo_tensor(indices, values, (rows, cols))
    benchmark.compare_providers(
        f"_sparse_sum(rows={rows}, cols={cols}, entries={entries})",
        {
            "torch": lambda: torch.ops.aten._sparse_sum(x),
            "triton-riscv": lambda: _sparse_sum(x),
        },
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (16384, 32768, 4194304),
        (65536, 8192, 5242880),
        (32768, 65536, 6291456),
    ]:
        bench__sparse_sum(*shape)
