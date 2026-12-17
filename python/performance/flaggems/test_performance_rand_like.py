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
def rand_kernel(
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
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK
    tl.store(out_ptr + off_0, r0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, r1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, r2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, r3, mask=off_3 < N, eviction_policy="evict_first")


def rand_like(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=None,
):
    if device is None:
        device = x.device
    if dtype is None:
        dtype = x.dtype

    out = torch.empty_like(x, device=device, dtype=dtype)
    N = x.numel()

    BLOCK = 1024

    def grid_fn(meta):
        return (triton.cdiv(N, BLOCK * UNROLL),)

    increment = triton.cdiv(N, UNROLL)
    philox_seed, philox_offset = philox_backend_seed_offset(increment)

    rand_kernel[grid_fn](out, N, philox_seed, philox_offset, BLOCK=BLOCK)
    return out


def bench_rand_like(size):
    torch.manual_seed(99)
    x = torch.empty(size)

    def check_samples(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert bool(((actual >= 0) & (actual < 1)).all())
        sample = actual.reshape(-1)[:262144].double()
        torch.testing.assert_close(
            sample.mean(),
            sample.new_tensor(0.5),
            rtol=0,
            atol=max(0.015, 8 * (0.08333333333333333 / sample.numel()) ** 0.5),
        )
        # Var(S²) = variance² / n * (kurtosis - 1 + 2 / (n - 1)).
        n = sample.numel()
        variance = 1.0 / 12.0
        kurtosis = 1.8
        relative_se = ((kurtosis - 1 + 2 / (n - 1)) / n) ** 0.5
        torch.testing.assert_close(
            sample.var(), sample.new_tensor(variance), rtol=10 * relative_se, atol=0.0
        )

    return benchmark.compare_providers(
        f"rand_like(size={size})",
        {
            "torch": lambda: torch.rand_like(x),
            "triton-riscv": lambda: rand_like(x),
        },
        check=check_samples,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [23749487, 30399343, 38711663]:
        bench_rand_like(size)
