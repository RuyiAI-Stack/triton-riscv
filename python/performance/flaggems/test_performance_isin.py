from pathlib import Path
import sys
import triton.language as tl
import triton
import math
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def isin_by_search_impl(
    global_pid,
    in0_ravel_ptr: tl.tensor,
    in1_sorted_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: int,
    N: int,
    log_n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    invert: tl.constexpr,
):
    r = tl.arange(0, BLOCK_M)
    i0 = global_pid * BLOCK_M + r
    mask = i0 < M

    in0_ravel = tl.load(in0_ravel_ptr + i0, mask=mask)

    out = tl.zeros_like(r).to(tl.int1)
    start = tl.zeros_like(r)
    end = start + N
    while_mask = start < end
    for i in range(log_n):
        mid = tl.where(while_mask, start + (end - start) // 2, 0)
        mid_val = tl.load(in1_sorted_ptr + mid, mask=while_mask)
        out = tl.where(while_mask, out | (mid_val == in0_ravel), out)
        start = tl.where(while_mask & (mid_val < in0_ravel), mid + 1, start)
        end = tl.where(while_mask & (mid_val > in0_ravel), mid, end)
        while_mask = start < end

    tl.store(out_ptr + i0, not out if invert else out, mask=mask)


@triton.jit
def isin_by_search_kernel(
    in0_ravel_ptr: tl.tensor,
    in1_sorted_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: int,
    N: int,
    log_n: tl.constexpr,
    BLOCK_M: tl.constexpr,
    tiles_per_cta: int,
    invert: tl.constexpr,
):
    pid = tl.program_id(0)
    ctas_num = tl.num_programs(0)
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        isin_by_search_impl(
            global_pid,
            in0_ravel_ptr,
            in1_sorted_ptr,
            out_ptr,
            M,
            N,
            log_n,
            BLOCK_M,
            invert,
        )


def launch_arg(BLOCK_M, BLOCK_N, N, num_warps):
    return BLOCK_M, min(BLOCK_N, triton.next_power_of_2(N)), num_warps


def _isin_small_test_set(
    in0: torch.tensor,
    in1: torch.tensor,
    invert: bool,
):
    in0_ravel = in0.contiguous().ravel()
    in1_ravel, _ = torch.sort(in1.ravel())
    M = in0_ravel.numel()
    N = in1_ravel.numel()
    if M <= 1048576:
        _, BLOCK_M, num_warps = launch_arg(None, 512, M, 8)
    elif M <= 4194304:
        _, BLOCK_M, num_warps = launch_arg(None, 1024, M, 8)
    elif M <= 8388608:
        _, BLOCK_M, num_warps = launch_arg(None, 2048, M, 16)
    elif M <= 268435456:
        _, BLOCK_M, num_warps = launch_arg(None, 4096, M, 32)
    else:
        _, BLOCK_M, num_warps = launch_arg(None, 2048, M, 16)
    log_n = int(math.log2(N)) + 1
    ctas_num = min(65536, triton.cdiv(M, BLOCK_M))
    tiles_per_cta = triton.cdiv(M, BLOCK_M * ctas_num)
    grid = (ctas_num,)
    out = torch.empty_like(in0_ravel, dtype=torch.bool)
    isin_by_search_kernel[grid](
        in0_ravel,
        in1_ravel,
        out,
        M,
        N,
        log_n,
        BLOCK_M,
        tiles_per_cta=tiles_per_cta,
        invert=invert,
        num_warps=num_warps,
    )
    return out.view_as(in0)


def bench_isin(size):
    torch.manual_seed(99)
    x = torch.randint(0, 10, (size,), device="cpu", dtype=torch.int64)
    y = torch.randint(0, 10, (50,), device="cpu", dtype=torch.int64)
    return benchmark.compare_providers(
        f"isin(size={size})",
        {
            "torch": lambda: torch.isin(x, y),
            "triton-riscv": lambda: _isin_small_test_set(x, y, invert=False),
        },
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [
        34814000,
        44561000,
        56746000,
    ]:
        bench_isin(size)
