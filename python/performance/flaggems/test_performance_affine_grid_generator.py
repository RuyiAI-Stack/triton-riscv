from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import torch.nn.functional as F

import torch
import triton
import triton.language as tl


@triton.jit
def affine_grid_generator_kernel(
    output_ptr,
    theta_ptr,
    H,
    W,
    OUTPUT_STRIDE0,
    OUTPUT_STRIDE1,
    OUTPUT_STRIDE2,
    OUTPUT_STRIDE3,
    THETA_STRIDE0,
    THETA_STRIDE1,
    THETA_STRIDE2,
    ALIGN_CORNERS: tl.constexpr,
):
    # output has shape [N, H, W, 2]
    # theta has shape [N, 2, 3]
    idx = tl.program_id(0)

    # Compute 4D index: (n, h, w, c)
    tmp = idx // 2
    c = idx % 2  # 0 for x, 1 for y
    w = tmp % W
    tmp = tmp // W
    h = tmp % H
    n = tmp // H

    # Load theta for batch n
    # theta[n, 0, 0], theta[n, 0, 1], theta[n, 0, 2]
    # theta[n, 1, 0], theta[n, 1, 1], theta[n, 1, 2]
    theta_base = n * THETA_STRIDE0
    theta_00 = tl.load(
        theta_ptr + theta_base + 0 * THETA_STRIDE1 + 0 * THETA_STRIDE2
    ).to(tl.float32)
    theta_01 = tl.load(
        theta_ptr + theta_base + 0 * THETA_STRIDE1 + 1 * THETA_STRIDE2
    ).to(tl.float32)
    theta_02 = tl.load(
        theta_ptr + theta_base + 0 * THETA_STRIDE1 + 2 * THETA_STRIDE2
    ).to(tl.float32)
    theta_10 = tl.load(
        theta_ptr + theta_base + 1 * THETA_STRIDE1 + 0 * THETA_STRIDE2
    ).to(tl.float32)
    theta_11 = tl.load(
        theta_ptr + theta_base + 1 * THETA_STRIDE1 + 1 * THETA_STRIDE2
    ).to(tl.float32)
    theta_12 = tl.load(
        theta_ptr + theta_base + 1 * THETA_STRIDE1 + 2 * THETA_STRIDE2
    ).to(tl.float32)

    # Compute normalized coordinates
    # align_corners=True: normalized = 2.0 * coord / (size - 1) - 1.0
    # align_corners=False: normalized = (2.0 * coord + 1.0) / size - 1.0
    h_float = h.to(tl.float32)
    w_float = w.to(tl.float32)
    if ALIGN_CORNERS:
        norm_x = 2.0 * w_float / (W - 1.0) - 1.0
        norm_y = 2.0 * h_float / (H - 1.0) - 1.0
    else:
        norm_x = (2.0 * w_float + 1.0) / W - 1.0
        norm_y = (2.0 * h_float + 1.0) / H - 1.0

    # Apply affine transformation
    # grid[n, h, w, 0] = theta[0,0] * norm_x + theta[0,1] * norm_y + theta[0,2]
    # grid[n, h, w, 1] = theta[1,0] * norm_x + theta[1,1] * norm_y + theta[1,2]
    if c == 0:
        result = theta_00 * norm_x + theta_01 * norm_y + theta_02
    else:
        result = theta_10 * norm_x + theta_11 * norm_y + theta_12

    # Store result
    output_offset = (
        n * OUTPUT_STRIDE0
        + h * OUTPUT_STRIDE1
        + w * OUTPUT_STRIDE2
        + c * OUTPUT_STRIDE3
    )
    tl.store(output_ptr + output_offset, result)


def affine_grid_generator(
    theta: torch.Tensor, size: torch.Size, align_corners: bool
) -> torch.Tensor:

    assert len(size) == 4, f"size must be 4D [N, C, H, W], got {len(size)} dims"
    N, C, H, W = size
    assert theta.shape == (N, 2, 3), f"theta must be shape (N, 2, 3), got {theta.shape}"

    # Output shape is [N, H, W, 2]
    output = torch.empty((N, H, W, 2), dtype=theta.dtype, device=theta.device)

    num_tasks = N * H * W * 2
    affine_grid_generator_kernel[(num_tasks,)](
        output,
        theta,
        H,
        W,
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output.stride(3),
        theta.stride(0),
        theta.stride(1),
        theta.stride(2),
        ALIGN_CORNERS=align_corners,
    )

    return output


def bench_affine_grid_generator(N):
    torch.manual_seed(99)
    H = 4
    W = 6
    align_corners = True
    theta = torch.randn(N, 2, 3, device="cpu", dtype=torch.float32)
    return benchmark.compare_providers(
        f"affine_grid_generator(N={N})",
        {
            "torch": lambda: F.affine_grid(
                theta, (N, 3, H, W), align_corners=align_corners
            ),
            "triton-riscv": lambda: affine_grid_generator(
                theta, (N, 3, H, W), align_corners=align_corners
            ),
        },
        rtol=0.0001,
        atol=0.0001,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for N in [2273173, 2909661, 3705271]:
        bench_affine_grid_generator(N)
