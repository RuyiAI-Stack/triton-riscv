import pytest
import torch
import triton
from triton.backends.triton_shared import driver as cpu_driver

from test_vec_add import add_kernel


def test_default_cpu_autotune(device):
    configs = [triton.Config({"BLOCK_SIZE": block}, num_warps=1) for block in (32, 64)]
    tuned_add = triton.autotune(configs=configs, key=["n_elements"])(add_kernel)
    n_elements = 97
    x = torch.arange(n_elements, dtype=torch.float32, device=device)
    y = x * 2
    output = torch.empty_like(x)

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    tuned_add[grid](x, y, output, n_elements)
    torch.testing.assert_close(output, x + y, atol=0, rtol=0)

    timings = tuned_add.configs_timings
    assert set(timings) == set(configs)
    for p50, p20, p80 in timings.values():
        assert 0 <= p20 <= p50 <= p80 < float("inf")
    assert tuned_add.best_config == min(timings, key=timings.get)

    output.fill_(float("nan"))
    tuned_add[grid](x, y, output, n_elements)
    assert tuned_add.configs_timings is timings
    torch.testing.assert_close(output, x + y, atol=0, rtol=0)


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"quantiles": (0.5, 0.2, 0.8)}, [3, 1.8, 4.8]),
        ({"quantiles": (0.5,)}, 3),
        ({"return_mode": "all"}, [1, 3, 6]),
        ({"return_mode": "min"}, 1),
        ({"return_mode": "max"}, 6),
        ({"return_mode": "median"}, 3),
        ({}, 10 / 3),
    ],
)
def test_cpu_benchmarker_statistics(monkeypatch, options, expected):
    now_ns = 0
    launch_times_ms = iter([100, 2, 2, 1, 3, 6])

    def launch():
        nonlocal now_ns
        now_ns += next(launch_times_ms) * 1_000_000

    monkeypatch.setattr(cpu_driver, "perf_counter_ns", lambda: now_ns)
    bench = triton.runtime.driver.active.get_benchmarker()
    assert bench(launch, warmup=3, rep=7, **options) == pytest.approx(expected)


@pytest.mark.parametrize("option", ["warmup", "rep"])
@pytest.mark.parametrize(
    "duration, error", [(float("nan"), ValueError), (float("inf"), OverflowError)]
)
def test_cpu_benchmarker_rejects_nonfinite_duration(option, duration, error):
    bench = triton.runtime.driver.active.get_benchmarker()

    with pytest.raises(error):
        bench(lambda: pytest.fail("unexpected launch"), **{option: duration})
