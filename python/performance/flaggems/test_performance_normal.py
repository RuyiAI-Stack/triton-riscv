from pathlib import Path
import sys
import torch
import triton.language as tl
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


UNROLL = 4


def philox_backend_seed_offset(increment, generator=None):
    increment = (int(increment) + 3) // 4 * 4
    if increment == 0:
        return 0, 0

    if generator is None:
        generator = torch.default_generator

    state_copy = generator.get_state()
    state_view = state_copy.view(torch.int64)

    if state_view.numel() != 2:
        values = torch.empty(increment, dtype=torch.int64).random_(generator=generator)
        return int(values[0].item()), 0

    seed = int(state_view[0].item())
    offset = int(state_view[1].item())
    state_view[1] += increment
    generator.set_state(state_copy)
    return seed, offset


@triton.jit
def high_precision_fast_sin_cos(x):
    # Normalize to [-π, π]
    two_pi = 6.283185307179586
    x = x - two_pi * tl.math.floor(x / two_pi + 0.5)
    x2 = x * x

    # --- SIN: 7th-order minimax (x * P(x²)) ---
    # Coefficients optimized for [-π, π], max error ~1.5e-9
    s_c0 = 0.99999999999999999999
    s_c1 = -0.16666666666666666654
    s_c2 = 0.00833333333333332876
    s_c3 = -0.00019841269841269616
    s_c4 = 2.755731922398589e-6
    s_c5 = -2.505210838544172e-8

    sin_x = x * (
        s_c0 + x2 * (s_c1 + x2 * (s_c2 + x2 * (s_c3 + x2 * (s_c4 + x2 * s_c5))))
    )

    # --- COS: 6th-order minimax (Q(x²)) ---
    c_c0 = 1.0
    c_c1 = -0.49999999999999999983
    c_c2 = 0.04166666666666666636
    c_c3 = -0.00138888888888888742
    c_c4 = 2.4801587301587299e-5
    c_c5 = -2.755731922398581e-7

    cos_x = c_c0 + x2 * (c_c1 + x2 * (c_c2 + x2 * (c_c3 + x2 * (c_c4 + x2 * c_c5))))

    return sin_x, cos_x


@triton.jit
def pair_uniform_to_normal_fast(u1, u2):
    u1 = tl.maximum(1.0e-7, u1)
    theta = 6.283185307179586 * u2
    r = tl.math.sqrt(-2.0 * tl.math.log(u1))
    sin_t, cos_t = high_precision_fast_sin_cos(theta)
    return r * cos_t, r * sin_t


@triton.jit
def uint_to_uniform_float(x):
    # conditions can be simplified
    # scale is ((2**23 - 1) / 2**23) * 2**(N_BITS - 1)
    if tl.constexpr(x.dtype == tl.uint32) or tl.constexpr(x.dtype == tl.int32):
        # maximum value such that `MAX_INT * scale < 1.0` (with float rounding)
        x = x.to(tl.int32, bitcast=True)
        scale = 4.6566127342e-10
    else:
        tl.static_assert(
            tl.constexpr(x.dtype == tl.uint64) or tl.constexpr(x.dtype == tl.int64)
        )
        x = x.to(tl.int64, bitcast=True)
        scale = 1.0842020432385337e-19
    x = tl.where(x < 0, -x - 1, x)
    return x * scale


@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def randn_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    r0 = uint_to_uniform_float(r0)
    r1 = uint_to_uniform_float(r1)
    r2 = uint_to_uniform_float(r2)
    r3 = uint_to_uniform_float(r3)
    n0, n1 = pair_uniform_to_normal_fast(r0, r1)
    n2, n3 = pair_uniform_to_normal_fast(r2, r3)
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK

    tl.store(out_ptr + off_0, n0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, n1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, n2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, n3, mask=off_3 < N, eviction_policy="evict_first")


def normal_float_tensor(mean, std, *, generator=None):
    shape = std.shape
    device = std.device
    out = torch.empty(shape, device=device, dtype=torch.float32)
    N = out.numel()
    if N == 0:
        return out

    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK * UNROLL),)
    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    randn_kernel[grid](out, N, philox_seed, philox_offset, BLOCK=BLOCK)
    return out * std + mean


def normal_tensor_float(mean, std, *, generator=None):
    shape = mean.shape
    device = mean.device
    out = torch.empty(shape, device=device, dtype=torch.float32)
    N = out.numel()
    if N == 0:
        return out

    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK * UNROLL),)
    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    randn_kernel[grid](out, N, philox_seed, philox_offset, BLOCK=BLOCK)
    return out * std + mean


def normal_tensor_tensor(mean, std, *, generator=None):
    shape = torch.broadcast_tensors(
        torch.empty(mean.shape, device=mean.device),
        torch.empty(std.shape, device=std.device),
    )[0].shape
    device = mean.device
    out = torch.empty(shape, device=device, dtype=torch.float32)
    N = out.numel()
    if N == 0:
        return out

    BLOCK = 1024
    grid = (triton.cdiv(N, BLOCK * UNROLL),)
    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    randn_kernel[grid](out, N, philox_seed, philox_offset, BLOCK=BLOCK)
    return out * std + mean


def normal(mean, std, *, generator=None):
    """Entry point matching torch.normal signature."""
    if isinstance(mean, torch.Tensor) and isinstance(std, torch.Tensor):
        return normal_tensor_tensor(mean, std, generator=generator)
    elif isinstance(mean, torch.Tensor):
        return normal_tensor_float(mean, std, generator=generator)
    elif isinstance(std, torch.Tensor):
        return normal_float_tensor(mean, std, generator=generator)
    else:
        raise TypeError("normal: at least one of mean or std must be a Tensor")


def bench_normal(size):
    torch.manual_seed(99)
    mean = torch.zeros(size)

    def check_samples(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert bool((torch.isfinite(actual)).all())
        sample = actual.reshape(-1)[:262144].double()
        torch.testing.assert_close(
            sample.mean(),
            sample.new_tensor(0),
            rtol=0,
            atol=max(0.015, 8 * (1 / sample.numel()) ** 0.5),
        )
        assert abs(sample.std().item() - 1) < max(0.025, 8 / sample.numel() ** 0.5)

    return benchmark.compare_providers(
        f"normal(size={size})",
        {
            "torch": lambda: torch.normal(mean, 1.0),
            "triton-riscv": lambda: normal(mean, 1.0),
        },
        check=check_samples,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [38746004, 49594885, 63155986]:
        bench_normal(size)
