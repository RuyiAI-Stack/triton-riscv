"""FlagGems CPU benchmark for group_gemm; extracted from group_gemm."""

import sys
from pathlib import Path
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _support_host_tensor_descriptor = True
except ImportError:
    _support_host_tensor_descriptor = False


def _get_sm_count():
    try:
        return torch.cuda.get_device_properties(0).multi_processor_count
    except Exception:
        return 108


def _supports_tma():
    try:
        cap = torch.cuda.get_device_capability()
        return cap[0] >= 9
    except Exception:
        return False


_support_tma = _supports_tma()


@triton.jit
def grouped_launch(
    pid,
    m,
    n,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    group_m: tl.constexpr,
):
    grid_m = tl.cdiv(m, block_m)
    grid_n = tl.cdiv(n, block_n)
    width = group_m * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * group_m, group_m)
    pid_m = group_id * group_m + (pid % group_size)
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


@triton.jit
def grouped_mm_tma_kernel(
    a_desc,
    b_desc,
    c_desc,
    C,
    offs,
    num_groups: tl.constexpr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    total_grid = tl.num_programs(axis=0)
    tile_idx = tl.program_id(axis=0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    last_problem_end = 0
    group_start = 0
    group_end = 0

    for group_idx in tl.range(num_groups):
        group_end = tl.load(offs + group_idx).to(tl.int32)
        m = group_end - group_start
        num_m_tiles = tl.cdiv(m, BLOCK_M)
        num_tiles = num_m_tiles * num_n_tiles

        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm, m, N, BLOCK_M, BLOCK_N, GROUP_M
                )

                offs_am = group_start + tile_m_idx * BLOCK_M
                offs_bn = tile_n_idx * BLOCK_N
                offs_bk = group_idx * K

                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                for k in tl.range(0, tl.cdiv(K, BLOCK_K)):
                    a = a_desc.load([offs_am, k * BLOCK_K])
                    b = b_desc.load([offs_bk + k * BLOCK_K, offs_bn])
                    accumulator = tl.dot(a, b, acc=accumulator, allow_tf32=False)

                c = accumulator.to(c_desc.dtype)

                if offs_am + BLOCK_M <= group_end:
                    c_desc.store([offs_am, offs_bn], c)
                else:
                    offs_cm = offs_am + tl.arange(0, BLOCK_M)
                    offs_cn = offs_bn + tl.arange(0, BLOCK_N)
                    c_ptrs = (
                        C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                    )
                    c_mask = (offs_cm[:, None] < group_end) & (offs_cn[None, :] < N)
                    tl.store(c_ptrs, c, mask=c_mask)

                tile_idx += total_grid

        last_problem_end = current_problem_end
        group_start = group_end


@triton.jit
def grouped_mm_kernel(
    A,
    B,
    C,
    offs,
    num_groups: tl.constexpr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    total_grid = tl.num_programs(axis=0)
    tile_idx = tl.program_id(axis=0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    last_problem_end = 0
    group_start = 0
    group_end = 0

    for group_idx in tl.range(num_groups):
        group_end = tl.load(offs + group_idx).to(tl.int32)
        m = group_end - group_start
        num_m_tiles = tl.cdiv(m, BLOCK_M)
        num_tiles = num_m_tiles * num_n_tiles

        current_problem_end = last_problem_end + num_tiles
        if tile_idx >= last_problem_end and tile_idx < current_problem_end:
            loop_count = (current_problem_end - tile_idx + total_grid - 1) // total_grid
            for _ in tl.range(loop_count):
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx, tile_n_idx = grouped_launch(
                    tile_idx_in_gemm, m, N, BLOCK_M, BLOCK_N, GROUP_M
                )

                offs_am = group_start + tile_m_idx * BLOCK_M
                offs_bn = tile_n_idx * BLOCK_N
                offs_bk = group_idx * K

                a_desc = tl.make_tensor_descriptor(
                    base=A,
                    shape=[M, K],
                    strides=[stride_am, stride_ak],
                    block_shape=[BLOCK_M, BLOCK_K],
                )

                b_desc = tl.make_tensor_descriptor(
                    base=B,
                    shape=[num_groups * K, N],
                    strides=[stride_bk, stride_bn],
                    block_shape=[BLOCK_K, BLOCK_N],
                )

                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                for k in tl.range(0, tl.cdiv(K, BLOCK_K)):
                    a = a_desc.load([offs_am, k * BLOCK_K])
                    b = b_desc.load([offs_bk + k * BLOCK_K, offs_bn])
                    accumulator = tl.dot(a, b, acc=accumulator, allow_tf32=False)

                c = accumulator.to(C.dtype.element_ty)

                c_desc = tl.make_tensor_descriptor(
                    base=C,
                    shape=[M, N],
                    strides=[stride_cm, stride_cn],
                    block_shape=[BLOCK_M, BLOCK_N],
                )

                if offs_am + BLOCK_M <= group_end:
                    c_desc.store([offs_am, offs_bn], c)
                else:
                    offs_cm = offs_am + tl.arange(0, BLOCK_M)
                    offs_cn = offs_bn + tl.arange(0, BLOCK_N)
                    c_ptrs = (
                        C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
                    )
                    c_mask = (offs_cm[:, None] < group_end) & (offs_cn[None, :] < N)
                    tl.store(c_ptrs, c, mask=c_mask)

                tile_idx += total_grid

        last_problem_end = current_problem_end
        group_start = group_end


def group_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    assert A.dim() == 2
    assert B.dim() == 3
    M, K = A.shape

    num_groups, BK, N = B.shape
    strideBK, strideBN = B.stride(1), B.stride(2)

    assert num_groups == offs.numel()
    NUM_SMS = _get_sm_count()
    C = A.new_empty(M, N)
    if _support_host_tensor_descriptor and _support_tma:
        dummy_block = [1, 1]

        a_desc = TensorDescriptor(A, A.shape, A.stride(), dummy_block)
        b_desc = TensorDescriptor(
            B, [num_groups * K, N], [strideBK, strideBN], dummy_block
        )
        c_desc = TensorDescriptor(C, C.shape, C.stride(), dummy_block)

        grouped_mm_tma_kernel[(NUM_SMS,)](
            a_desc,
            b_desc,
            c_desc,
            C,
            offs,
            num_groups,
            M,
            N,
            K,
            C.stride(0),
            C.stride(1),
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            GROUP_M=8,
        )
    else:
        grouped_mm_kernel[(NUM_SMS,)](
            A,
            B,
            C,
            offs,
            num_groups,
            M,
            N,
            K,
            A.stride(0),
            A.stride(1),
            strideBK,
            strideBN,
            C.stride(0),
            C.stride(1),
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            GROUP_M=8,
        )

    return C


def bench_group_gemm(groups, rows, k, n):
    x = torch.randn(groups * rows, k, dtype=torch.float32)
    w = torch.randn(groups, k, n, dtype=torch.float32)
    offsets = torch.arange(1, groups + 1, dtype=torch.int32) * rows
    benchmark.compare_providers(
        f"group_gemm(groups={groups}, rows={rows}, k={k}, n={n})",
        {
            "torch": lambda: torch.bmm(x.view(groups, rows, k), w).reshape(
                groups * rows, n
            ),
            "triton-riscv": lambda: group_mm(x, w, offsets),
        },
        rtol=1e-3,
        atol=3e-3,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for shape in [
        (16, 1536, 2048, 2048),
        (32, 1024, 2048, 1536),
        (8, 2048, 3072, 2048),
    ]:
        bench_group_gemm(*shape)
