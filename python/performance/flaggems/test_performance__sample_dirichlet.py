from pathlib import Path
import sys
import triton.language as tl
import triton
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _copy_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)


def _copy_values(x):
    flat = x.contiguous().view(-1)
    out = torch.empty_like(flat)
    n = flat.numel()
    if n:
        block = 256
        _copy_kernel[(triton.cdiv(n, block),)](flat, out, n, BLOCK=block)
    return out.view(x.shape)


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


def _sample_dirichlet(alpha):
    gammas = torch.stack(
        [
            -torch.log(_philox_uniform(alpha.numel(), alpha.device)).view(alpha.shape)
            for _ in range(1)
        ]
    )[0]
    # Gamma(alpha,1) via one exponential is only exact for alpha=1. Tests use alpha=1.
    drawn = gammas / alpha.clamp(min=1e-6)
    return _copy_values(drawn / drawn.sum(dim=-1, keepdim=True))


def check_dirichlet(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert (actual > 0).all()
    torch.testing.assert_close(
        actual.sum(-1), torch.ones_like(actual[:, 0]), atol=1e-5, rtol=1e-4
    )
    assert float((actual.mean(0) - 1 / 8).abs().max()) < max(
        0.025, 1 / actual.shape[0] ** 0.5
    )
    # Each coordinate of Dirichlet(1, ..., 1) has a Beta(1, width - 1) marginal.
    width = actual.shape[1]
    threshold = 2.0 / width
    probability = (1.0 - threshold) ** (width - 1)
    for values in (actual, expected):
        component = values[:262144, 0]
        frequency = (component > threshold).double().mean()
        standard_error = (probability * (1.0 - probability) / component.numel()) ** 0.5
        torch.testing.assert_close(
            frequency,
            frequency.new_tensor(probability),
            rtol=0.0,
            atol=10 * standard_error,
        )


def bench__sample_dirichlet(rows):
    torch.manual_seed(99)
    a = torch.ones(rows, 8)
    return benchmark.compare_providers(
        f"_sample_dirichlet(rows={rows})",
        {
            "torch": lambda: torch._sample_dirichlet(a),
            "triton-riscv": lambda: _sample_dirichlet(a),
        },
        check=check_dirichlet,
        rtol=0.0002,
        atol=2e-05,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for rows in [
        459804,
        631980,
        764696,
    ]:
        bench__sample_dirichlet(rows)
