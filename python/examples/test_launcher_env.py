"""Launcher environment-contract regression tests.

driver.launch() probes TRITON_SHARED_SANITIZER_TYPE, OMP_NUM_THREADS, and
TRITON_RISCV_OPENMP_THREADS on every kernel launch, so environment changes
made between calls must be picked up by the next call: invalid values must
raise at launch time, and valid changes must re-select the matching compiled
launcher variant. These tests pin that per-call contract; any change that
caches the environment at import or construction time fails them.

Platform scope: the helper-level expectations hold everywhere, but Windows
disables ordinary OpenMP unconditionally and builds launchers as .pyd via
cl, so the launcher-variant tests (which count .so artifacts from the
non-Windows g++ build path) are skipped on Windows and the ordinary-OpenMP
expectations state the Windows result explicitly.
"""

import platform

import pytest
import torch

import triton
import triton.language as tl
from triton.backends.triton_shared.driver import (
    _get_openmp_num_threads,
    _get_ordinary_openmp_config,
    _get_sanitizer_type,
)

IS_WINDOWS = platform.system() == "Windows"

# Launcher shared objects are .so on the non-Windows g++ build path; the
# Windows cl path emits .pyd instead. The artifact-counting tests are skipped
# on Windows (see requires_posix_launcher_build), so they glob .so only.
LAUNCHER_SO_GLOB = "__triton_shared_ref_cpu_kernel_launcher_*.so"

requires_posix_launcher_build = pytest.mark.skipif(
    IS_WINDOWS,
    reason="launcher variants build via the non-Windows g++ path (.so artifacts)",
)


@pytest.fixture(autouse=True)
def clean_launcher_env(monkeypatch):
    # Every launch and helper probe in this module must start from the unset
    # baseline for the three launcher environment variables: values exported
    # by the invoking shell would silently change which launcher variant the
    # first launch of every test builds. Tests then set what they exercise.
    for var in (
        "TRITON_RISCV_OPENMP_THREADS",
        "OMP_NUM_THREADS",
        "TRITON_SHARED_SANITIZER_TYPE",
    ):
        monkeypatch.delenv(var, raising=False)


@triton.jit
def scale_kernel(x_ptr, y_ptr, n, SCALE: tl.constexpr):
    offs = tl.program_id(0) * 128 + tl.arange(0, 128)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(y_ptr + offs, x * SCALE, mask=m)


def run_scale(x):
    y = torch.empty_like(x)
    n = x.numel()
    scale_kernel[(triton.cdiv(n, 128),)](x, y, n, SCALE=3)
    return y


# Distinct signature from scale_kernel, so this kernel gets its own launcher
# closure with empty per-process launcher caches; only the variant-selection
# tests below use it, keeping them independent of the other tests' launches.
@triton.jit
def bias_scale_kernel(x_ptr, bias_ptr, y_ptr, n, SCALE: tl.constexpr):
    offs = tl.program_id(0) * 128 + tl.arange(0, 128)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    bias = tl.load(bias_ptr + 0)
    tl.store(y_ptr + offs, x * SCALE + bias, mask=m)


def run_bias_scale(x, bias):
    y = torch.empty_like(x)
    n = x.numel()
    bias_scale_kernel[(triton.cdiv(n, 128),)](x, bias, y, n, SCALE=3)
    return y


# Third distinct signature, for the custom-OpenMP transition test below.
# Launcher closures (and their per-process launcher caches) are shared per
# signature: the generated launcher source depends only on the argument type
# sequence, not on env or constexpr values. scale_kernel's and bias_scale's
# closures are already populated by the tests above, so counting artifacts
# from a clean closure requires a signature no other test launches.
@triton.jit
def affine_kernel(x_ptr, y_ptr, n, SCALE: tl.constexpr, BIAS: tl.constexpr):
    offs = tl.program_id(0) * 128 + tl.arange(0, 128)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(y_ptr + offs, x * SCALE + BIAS, mask=m)


def run_affine(x):
    y = torch.empty_like(x)
    n = x.numel()
    affine_kernel[(triton.cdiv(n, 128),)](x, y, n, SCALE=3, BIAS=0.5)
    return y


def launcher_artifacts(cache_dir):
    return sorted(p.name for p in cache_dir.rglob(LAUNCHER_SO_GLOB))


def reference(x):
    return x * 3


def test_openmp_threads_invalid_after_launch_raises(device, monkeypatch):
    x = torch.arange(1, 257, dtype=torch.float32, device=device)
    assert torch.equal(run_scale(x), reference(x))
    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "not-an-int")
    with pytest.raises(ValueError, match="must be an integer thread count"):
        run_scale(x)


def test_openmp_threads_negative_after_launch_raises(device, monkeypatch):
    x = torch.arange(1, 257, dtype=torch.float32, device=device)
    assert torch.equal(run_scale(x), reference(x))
    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "-1")
    with pytest.raises(ValueError, match="must be non-negative"):
        run_scale(x)


def test_sanitizer_type_invalid_after_launch_raises(device, monkeypatch):
    x = torch.arange(1, 257, dtype=torch.float32, device=device)
    assert torch.equal(run_scale(x), reference(x))
    monkeypatch.setenv("TRITON_SHARED_SANITIZER_TYPE", "bogus")
    with pytest.raises(
        Exception, match="TRITON_SHARED_SANITIZER_TYPE bogus is invalid"
    ):
        run_scale(x)


@pytest.mark.parametrize(
    ("env_value", "posix_expected"),
    [
        (None, (None, False)),
        ("1", ("1", False)),
        ("2", ("2", True)),
    ],
)
def test_ordinary_openmp_config_values(monkeypatch, env_value, posix_expected):
    # On non-Windows systems the value passes through and only "1" keeps
    # ordinary OpenMP off; Windows disables it unconditionally, so every row
    # collapses to (None, False) there.
    expected = (None, False) if IS_WINDOWS else posix_expected
    if env_value is not None:
        monkeypatch.setenv("OMP_NUM_THREADS", env_value)
    assert _get_ordinary_openmp_config("") == expected


def test_sanitizer_type_unset_is_empty_string():
    # The module baseline fixture leaves TRITON_SHARED_SANITIZER_TYPE unset.
    assert _get_sanitizer_type() == ""


@requires_posix_launcher_build
def test_omp_num_threads_change_selects_new_launcher(device, monkeypatch, tmp_path):
    # Toggling OMP_NUM_THREADS between two disabled values ("1" and unset)
    # changes the launcher cache key, so the next launch must build and use a
    # second launcher variant; toggling back must reuse the first one without
    # building a third. Kernel results stay bit-identical throughout.
    cache_dir = tmp_path / "triton-cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    x = torch.arange(1, 257, dtype=torch.float32, device=device)
    bias = torch.tensor([0.5], dtype=torch.float32, device=device)

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    first = run_bias_scale(x, bias)
    assert torch.equal(first, x * 3 + 0.5)
    one_variant = launcher_artifacts(cache_dir)
    assert len(one_variant) == 1

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    second = run_bias_scale(x, bias)
    assert torch.equal(second, first)
    two_variants = launcher_artifacts(cache_dir)
    assert len(two_variants) == 2
    assert one_variant[0] in two_variants

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    third = run_bias_scale(x, bias)
    assert torch.equal(third, first)
    assert launcher_artifacts(cache_dir) == two_variants


@requires_posix_launcher_build
def test_openmp_threads_enabled_to_empty_selects_disabled_launcher(
    device, monkeypatch, tmp_path
):
    # Empty TRITON_RISCV_OPENMP_THREADS means 0, custom OpenMP off: parsed by
    # the driver's own helper and honored by the next launch. The transition
    # happens between launches of the same compiled kernel: identical
    # arguments hit the jit kernel cache, and the launcher closure is shared
    # per signature regardless of environment, so only the per-launch
    # environment read inside the closure can distinguish the three phases.
    # A launch path that caches the environment at closure creation, or drops
    # the custom thread count from the launcher cache key, reuses the enabled
    # launcher for the empty phase and fails the artifact counts.
    cache_dir = tmp_path / "triton-cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    x = torch.arange(1, 257, dtype=torch.float32, device=device)
    expected = x * 3 + 0.5

    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "4")
    first = run_affine(x)
    assert torch.equal(first, expected)
    enabled = launcher_artifacts(cache_dir)
    assert len(enabled) == 1

    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "")
    # The same helper the launch path calls parses empty as 0.
    assert _get_openmp_num_threads() == 0
    second = run_affine(x)
    assert torch.equal(second, first)
    disabled = launcher_artifacts(cache_dir)
    assert len(disabled) == 2
    assert enabled[0] in disabled

    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "4")
    third = run_affine(x)
    assert torch.equal(third, first)
    # Switching back reuses the enabled variant without a third build.
    assert launcher_artifacts(cache_dir) == disabled
