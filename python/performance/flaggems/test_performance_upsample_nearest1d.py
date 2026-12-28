from pathlib import Path
import sys
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def upsample_nearest1d_kernel(
    ptr_o,
    ptr_i,
    N,
    C,
    OL,
    IL,
    reciprocal_scale_l,
    BLOCK_SIZE: tl.constexpr,
    SAME_L: tl.constexpr,
    USE_INT32_IDX: tl.constexpr,
):
    if USE_INT32_IDX:
        pid = tl.program_id(axis=0)
    else:
        pid = tl.program_id(axis=0).to(tl.int64)
    nc_stride = tl.num_programs(axis=1)
    NC = N * C
    nc_iter = tl.program_id(axis=1)

    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < OL
    ol = idx % OL

    if SAME_L:
        il = ol
    else:
        il = tl.minimum(
            tl.math.floor(ol.to(tl.float32) * reciprocal_scale_l).to(tl.int32),
            IL - 1,
        )

    offset_o = nc_iter * OL + ol
    offset_i = nc_iter * IL + il
    src_index_stride = nc_stride * IL
    dst_index_stride = nc_stride * OL

    while nc_iter < NC:
        data = tl.load(ptr_i + offset_i, mask=mask, other=0.0)
        tl.store(ptr_o + offset_o, data, mask=mask)
        ptr_i += src_index_stride
        ptr_o += dst_index_stride
        nc_iter += nc_stride


def upsample_nearest1d(
    input: torch.Tensor,
    output_size: tuple[int] | None = None,
    scales: float | None = None,
) -> torch.Tensor:
    assert input.ndim == 3, "The ndim of input must be 3"
    assert output_size is not None or scales is not None, (
        "Either output_size or scales should be defined."
    )

    OL = output_size[0] if output_size is not None else int(input.shape[2] * scales)
    N, C, IL = input.shape

    if scales is not None:
        reciprocal_scale_l = float(
            torch.tensor(1.0 / scales, dtype=torch.float32).item()
        )
    else:
        # Use float32 division to match PyTorch's behavior
        reciprocal_scale_l = float(
            (
                torch.tensor(IL, dtype=torch.float32)
                / torch.tensor(OL, dtype=torch.float32)
            ).item()
        )

    # allocate output
    output = torch.empty((N, C, OL), device=input.device, dtype=input.dtype)
    total_threads = OL
    grid = (
        triton.cdiv(total_threads, 1024),
        triton.cdiv(N * C, 4),
    )
    same_l = IL == OL

    upsample_nearest1d_kernel[grid](
        output,
        input,
        N,
        C,
        OL,
        IL,
        reciprocal_scale_l,
        BLOCK_SIZE=1024,
        SAME_L=same_l,
        USE_INT32_IDX=OL * N * C < 2**31,
    )
    return output


def bench_upsample_nearest1d(input_shape, output_size):
    x = torch.randn(input_shape, device="cpu", dtype=torch.float32)
    input_label = "x".join(map(str, input_shape))
    output_label = "x".join(map(str, output_size))
    return benchmark.compare_providers(
        f"upsample_nearest1d({input_label} -> {output_label})",
        {
            "torch": lambda: F.interpolate(x, size=output_size, mode="nearest"),
            "triton-riscv": lambda: upsample_nearest1d(x, output_size),
        },
        rtol=2e-4,
        atol=2e-5,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for input_shape, output_size in [
        ((6108, 2, 16384), (32768,)),
        ((10172, 4, 12288), (8192,)),
        ((10853, 1, 8192), (32768,)),
    ]:
        bench_upsample_nearest1d(input_shape, output_size)
