from pathlib import Path
import sys
import torch
import triton.language as tl
import triton
import functools
import operator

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


@triton.jit
def poisson_large_lambda(lam, seed, c0, c1, z):
    """Normal approximation for Poisson with large lambda.
    Poisson(lambda) ~ N(lambda, lambda) for large lambda.
    Uses Box-Muller transform.
    """
    # Generate two uniform random numbers for Box-Muller
    r0, r1, r2, r3 = tl.philox(seed, c0, c1, z, z)
    u1 = uint_to_uniform_float(r0)
    u2 = uint_to_uniform_float(r1)

    # Avoid log(0)
    u1 = tl.maximum(u1, 1e-10)

    # Box-Muller transform for standard normal
    two_pi = 6.283185307179586
    r = tl.sqrt(-2.0 * tl.log(u1))
    theta = two_pi * u2
    normal_sample = r * tl.cos(theta)

    # Transform to Poisson approximation: mean=lam, std=sqrt(lam)
    result = lam + tl.sqrt(lam) * normal_sample

    # Poisson must be non-negative integer
    result = tl.maximum(result, 0.0)
    result = tl.floor(result + 0.5)  # Round to nearest integer

    return result


@triton.jit
def poisson_small_lambda(lam, seed, c0, c1, z, MAX_ITERS: tl.constexpr):
    """Knuth's algorithm for Poisson sampling with small lambda.
    Returns the count of exponential inter-arrival times that sum to <= 1.
    Uses inverse transform: -log(U) / lam for exponential samples.
    """
    # L = exp(-lambda)
    L = tl.exp(-lam)
    k = (lam * 0).to(tl.int32)  # Initialize counter to 0
    p = lam * 0.0 + 1.0  # Initialize p to 1.0

    # We need to iterate. Each iteration we multiply p by a uniform random.
    # Continue while p > L.
    for _ in range(MAX_ITERS):
        # Generate uniform random
        r0, r1, r2, r3 = tl.philox(seed, c0, c1, z, z)
        u = uint_to_uniform_float(r0)
        # Ensure u is not 0 to avoid issues
        u = tl.maximum(u, 1e-10)
        p = p * u
        # Increment counter where p > L
        k = tl.where(p > L, k + 1, k)
        # Update counter for next iteration
        c0 = c0 + 1

    return k.to(tl.float32)


@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def poisson_kernel(
    inp_ptr,
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
    LAMBDA_THRESHOLD: tl.constexpr,
    MAX_ITERS: tl.constexpr,
):
    """Poisson sampling kernel.
    For each input lambda:
    - If lambda < LAMBDA_THRESHOLD: use Knuth's algorithm
    - Otherwise: use normal approximation.
    """
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0_base = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N

    # Load input lambda values
    lam = tl.load(inp_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Clamp lambda to non-negative
    lam = tl.maximum(lam, 0.0)

    # Use different algorithms based on lambda size
    use_small = lam < LAMBDA_THRESHOLD

    # For small lambda: Knuth's algorithm
    # Each thread needs its own random state offset based on position and iteration count
    c0_small = c0_base + offs.to(tl.uint32) * MAX_ITERS
    z = c0_small * 0
    small_result = poisson_small_lambda(lam, philox_seed, c0_small, c1, z, MAX_ITERS)

    # For large lambda: normal approximation
    c0_large = c0_base + offs.to(tl.uint32)
    z_large = c0_large * 0
    large_result = poisson_large_lambda(lam, philox_seed, c0_large, c1, z_large)

    # Select result based on lambda size
    result = tl.where(use_small, small_result, large_result)

    tl.store(out_ptr + offs, result, mask=mask)


def volume(shape: tuple[int]) -> int:
    return functools.reduce(operator.mul, shape, 1)


def poisson(input, generator=None):
    """Returns a tensor of the same size as input with each element sampled
    from a Poisson distribution with rate parameter given by the corresponding
    element in input.

    Args:
        input (Tensor): the input tensor containing the rates of the Poisson distribution
        generator (torch.Generator, optional): a pseudorandom number generator for sampling

    Returns:
        Tensor: output tensor with Poisson samples
    """
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), f"Unsupported dtype: {input.dtype}"

    # Ensure input is contiguous
    inp = input.contiguous()
    N = volume(inp.shape)

    # Create output tensor with same shape and dtype as input
    out = torch.empty_like(inp)

    if N == 0:
        return out

    # Parameters for the algorithm
    LAMBDA_THRESHOLD = 30  # Threshold for switching between algorithms
    MAX_ITERS = 64  # Maximum iterations for Knuth's algorithm

    # Calculate grid
    BLOCK = 256
    grid = (triton.cdiv(N, BLOCK),)

    # Get random seed and offset
    # Each element may need up to MAX_ITERS random numbers for small lambda case
    increment = triton.cdiv(N * MAX_ITERS, 4)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )

    poisson_kernel[grid](
        inp,
        out,
        N,
        philox_seed,
        philox_offset,
        BLOCK=BLOCK,
        LAMBDA_THRESHOLD=LAMBDA_THRESHOLD,
        MAX_ITERS=MAX_ITERS,
    )

    return out


def bench_poisson(size):
    torch.manual_seed(99)
    x = torch.full((size,), 3.0)

    def check_samples(actual, expected):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert bool(((actual >= 0) & (actual == actual.floor())).all())
        sample = actual.reshape(-1)[:262144].double()
        torch.testing.assert_close(
            sample.mean(),
            sample.new_tensor(3),
            rtol=0,
            atol=max(0.015, 8 * (3 / sample.numel()) ** 0.5),
        )
        # Var(S²) = variance² / n * (kurtosis - 1 + 2 / (n - 1)).
        n = sample.numel()
        variance = 3.0
        kurtosis = 3 + 1 / 3
        relative_se = ((kurtosis - 1 + 2 / (n - 1)) / n) ** 0.5
        torch.testing.assert_close(
            sample.var(), sample.new_tensor(variance), rtol=10 * relative_se, atol=0.0
        )

    return benchmark.compare_providers(
        f"poisson(size={size})",
        {
            "torch": lambda: torch.poisson(x),
            "triton-riscv": lambda: poisson(x),
        },
        check=check_samples,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for size in [4753333, 6084266, 7747932]:
        bench_poisson(size)
