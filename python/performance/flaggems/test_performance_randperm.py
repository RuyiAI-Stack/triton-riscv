import operator
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


@triton.jit
def _randperm_random_word(seed, low, high, attempt):
    zero = tl.full(low.shape, 0, tl.uint32)
    a, b, _, _ = tl.philox(seed, low, high, attempt, zero)
    return (a.to(tl.uint64) << 32) | b.to(tl.uint64)


@triton.jit(do_not_specialize=["seed"])
def _randperm_partners_kernel(partners, n, seed, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < n
    bound = tl.where(valid, pos + 1, 1).to(tl.uint64)
    # Reject the incomplete interval so every partner in [0, pos] is equiprobable.
    threshold = (tl.full((BLOCK,), 0, tl.uint64) - bound) % bound
    low = pos.to(tl.uint32)
    high = (pos.to(tl.uint64) >> 32).to(tl.uint32)
    attempt = tl.full((BLOCK,), 0, tl.uint32)
    word = _randperm_random_word(seed, low, high, attempt)
    reject = word < threshold
    while tl.sum(reject.to(tl.int32), axis=0) != 0:
        attempt += 1
        fresh_word = _randperm_random_word(seed, low, high, attempt)
        word = tl.where(reject, fresh_word, word)
        reject = word < threshold
    tl.store(partners + pos, word % bound, mask=valid)


@triton.jit
def _randperm_shuffle_kernel(result, partners, n, stride):
    # Inside-out Fisher-Yates. Only initialized prefix entries may be read.
    tl.store(result, 0)
    for i in range(1, n.to(tl.int64)):
        j = tl.load(partners + i).to(tl.int64)
        previous = tl.load(result + j * stride, mask=j < i, other=0)
        tl.store(result + i * stride, previous, mask=j < i)
        tl.store(result + j * stride, i)


def randperm(
    n,
    *,
    generator=None,
    out=None,
    dtype=None,
    layout=torch.strided,
    device=None,
    requires_grad=False,
    pin_memory=False,
):
    """Return a shuffled range on CPU, using int64 by default."""
    n = operator.index(n)
    if n < 0:
        raise ValueError("randperm expects a non-negative length")
    if dtype is None:
        dtype = torch.int64 if out is None else out.dtype
    if dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("randperm supports int16, int32 and int64")
    if n - 1 > torch.iinfo(dtype).max:
        raise ValueError(f"values up to {n - 1} are not representable in {dtype}")
    if layout != torch.strided:
        raise ValueError("randperm requires strided layout")
    if requires_grad:
        raise RuntimeError("An integer permutation cannot require gradients")

    if out is None:
        result = torch.empty(n, dtype=dtype, device=device, pin_memory=pin_memory)
    else:
        if out.dtype != dtype or out.layout != layout:
            raise ValueError("out must have the requested dtype and layout")
        if device is not None and out.device != torch.device(device):
            raise ValueError("out must be on the requested device")
        if out.shape != (n,):
            out.resize_(n)
        if n > 1 and out.stride(0) == 0:
            raise ValueError("out has overlapping elements")
        result = out

    if n == 0:
        return result
    if n == 1:
        return result.zero_()

    # Drawing the Philox key advances the caller's generator (or the CPU default).
    seed = (
        torch.empty((), device=result.device, dtype=torch.int64)
        .random_(generator=generator)
        .item()
    )
    partner_dtype = torch.int32 if n <= 2**31 else torch.int64
    partners = torch.empty(n, dtype=partner_dtype, device=result.device)
    block = 256
    _randperm_partners_kernel[(triton.cdiv(n, block),)](partners, n, seed, BLOCK=block)
    _randperm_shuffle_kernel[(1,)](result, partners, n, result.stride(0))
    return result


def check_permutations(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError("randperm returned an unexpected shape or dtype")
    n = expected.numel()
    for permutation in (actual, expected):
        low, high = torch.aminmax(permutation)
        if low.item() != 0 or high.item() != n - 1:
            raise AssertionError(
                "randperm returned a value outside the requested range"
            )
        seen = torch.zeros(n, dtype=torch.bool, device=permutation.device)
        seen.index_fill_(0, permutation.long(), True)
        if not seen.all().item():
            raise AssertionError("randperm returned duplicate or missing values")


def bench_randperm(n, dtype):
    torch_generator = torch.Generator(device="cpu").manual_seed(99)
    triton_generator = torch.Generator(device="cpu").manual_seed(99)
    return benchmark.compare_providers(
        f"randperm(n={n}, dtype={dtype})",
        {
            "torch": lambda: torch.randperm(
                n, dtype=dtype, device="cpu", generator=torch_generator
            ),
            "triton-riscv": lambda: randperm(
                n, dtype=dtype, device="cpu", generator=triton_generator
            ),
        },
        check=check_permutations,
    )


if __name__ == "__main__":
    benchmark.select_cpu_backend()
    for n, dtype in [
        (12_000_011, torch.int64),
        (20_000_000, torch.int32),
        (32_000_003, torch.int64),
    ]:
        bench_randperm(n, dtype)
