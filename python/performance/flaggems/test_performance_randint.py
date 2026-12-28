from pathlib import Path
import sys
import torch
import triton.language as tl
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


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
def uniform_kernel(
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    from_,
    to,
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
    r0 = uint_to_uniform_float(r0) * (to - from_) + from_
    r1 = uint_to_uniform_float(r1) * (to - from_) + from_
    r2 = uint_to_uniform_float(r2) * (to - from_) + from_
    r3 = uint_to_uniform_float(r3) * (to - from_) + from_
    off_0 = tl.program_id(0) * BLOCK * 4 + tl.arange(0, BLOCK)
    off_1 = off_0 + BLOCK
    off_2 = off_1 + BLOCK
    off_3 = off_2 + BLOCK
    tl.store(out_ptr + off_0, r0, mask=off_0 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_1, r1, mask=off_1 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_2, r2, mask=off_2 < N, eviction_policy="evict_first")
    tl.store(out_ptr + off_3, r3, mask=off_3 < N, eviction_policy="evict_first")


def _philox_uniform(n, device):

    out = torch.empty(n, dtype=torch.float32, device=device)
    if n == 0:
        return out
    block = 128
    increment = triton.cdiv(n, 4)
    seed, offset = philox_backend_seed_offset(increment)
    uniform_kernel[(triton.cdiv(n, block * 4),)](
        out, n, seed, offset, 0.0, 1.0, BLOCK=block
    )
    return out.clamp(1e-6, 1 - 1e-6)


def randint(
    low, high=None, size=None, *, dtype=torch.int64, device="cpu", generator=None
):
    _ = generator
    if high is None:
        high = low
        low = 0
    if isinstance(high, (tuple, list)):
        size = high
        high = low
        low = 0
    if size is None:
        raise TypeError("randint requires a size")
    n = 1
    for dim in size:
        n *= dim
    u = _philox_uniform(n, device)
    span = int(high) - int(low)
    values = (u * span).to(torch.int64) + int(low)
    return values.view(size).to(dtype)


def bench_randint(size):
    torch.manual_seed(99)

    def check_samples(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert bool(((actual >= 0) & (actual < 5)).all())
        sample = actual.reshape(-1)[:262144].double()
        torch.testing.assert_close(
            sample.mean(),
            sample.new_tensor(2),
            rtol=0,
            atol=max(0.015, 8 * (2 / sample.numel()) ** 0.5),
        )
        # Each category frequency has standard error sqrt(p * (1 - p) / n).
        p = 1.0 / 5
        counts = torch.bincount(sample.to(torch.int64), minlength=5)
        frequencies = counts.double() / sample.numel()
        se = (p * (1.0 - p) / sample.numel()) ** 0.5
        torch.testing.assert_close(
            frequencies, torch.full_like(frequencies, p), rtol=0.0, atol=10 * se
        )

    return benchmark.compare_providers(
        f"randint(size={size})",
        {
            "torch": lambda: torch.randint(0, 5, (size,)),
            "triton-riscv": lambda: randint(0, 5, (size,)),
        },
        check=check_samples,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [30768823, 39384093, 50153181]:
        bench_randint(size)
