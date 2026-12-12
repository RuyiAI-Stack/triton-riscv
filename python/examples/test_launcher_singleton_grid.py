"""Singleton-grid OpenMP serialization regression tests.

The launcher's grid parallel-for pragma carries an if-clause that serializes
the exact (1, 1, 1) grid (team of one, no fork/join) while any other grid
keeps the multi-thread team. Pinned on the driver's real paths:

- grid write contract: singleton, per-axis, multi-axis, and zero-axis grids
  write exactly the covered elements and leave the rest untouched (NaN
  sentinel), under the serial, custom-OpenMP, and ordinary-OpenMP variants;
- environment changes between launches re-select the matching variant with
  correct writes;
- the finalized launcher C source, captured on the real cache-key path with
  the artifact named by the driver-computed key, selects the expected pragma
  per launcher environment; TSan combinations stop at the build boundary
  (LD_PRELOAD refusal), so no TSan runtime is needed;
- launch hooks fire enter/exit once per launch, in order, on the OpenMP path;
- a C team-count probe over the launcher's loop shape: with the
  driver-selected pragma the singleton grid runs on a team of one, while the
  pre-patch pragma runs it on a multi-thread team.

Pinned on the non-Windows g++ build path; skipped on Windows.
"""

import platform
import subprocess

import pytest
import torch

import triton
import triton.language as tl
from triton import knobs
from triton.backends.triton_shared import driver as ts_driver

IS_WINDOWS = platform.system() == "Windows"

pytestmark = pytest.mark.skipif(
    IS_WINDOWS,
    reason="OpenMP launcher behavior is pinned on the non-Windows g++ build path",
)

# Expected pragma text in the finalized launcher C source, kept independent
# of the driver's own constants so a driver change cannot silently re-pin
# these expectations.
GRID_COND = "gridX != 1 || gridY != 1 || gridZ != 1"
CUSTOM8_PRAGMA = f"#pragma omp parallel for collapse(3) num_threads(8) if({GRID_COND})"
ORDINARY8_PRAGMA = f"#pragma omp parallel for collapse(3) if({GRID_COND})"
PLAIN_PRAGMA = "#pragma omp parallel for collapse(3)"
# The pre-patch custom-OpenMP pragma (no if-clause), for the team-count
# differential probe.
NO_IF_PRAGMA = "#pragma omp parallel for collapse(3) num_threads(8)"

BUCKET = 64
LAUNCHER_SO_GLOB = "__triton_shared_ref_cpu_kernel_launcher_*.so"

MATRIX_SHAPES = [
    (1, 1, 1),
    (1, 2, 1),
    (2, 2, 2),
    (4, 1, 1),
    (0, 1, 1),
    (1, 0, 1),
    (1, 1, 0),
]

ENV_MODES = ["serial", "custom8", "ordinary8"]


@pytest.fixture(autouse=True)
def clean_launcher_env(monkeypatch):
    for var in (
        "TRITON_RISCV_OPENMP_THREADS",
        "OMP_NUM_THREADS",
        "TRITON_SHARED_SANITIZER_TYPE",
    ):
        monkeypatch.delenv(var, raising=False)


def apply_mode(monkeypatch, mode):
    if mode == "custom8":
        monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "8")
    elif mode == "ordinary8":
        monkeypatch.setenv("OMP_NUM_THREADS", "8")
    elif mode == "tsan":
        monkeypatch.setenv("TRITON_SHARED_SANITIZER_TYPE", "tsan")
    elif mode == "custom8-tsan":
        monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "8")
        monkeypatch.setenv("TRITON_SHARED_SANITIZER_TYPE", "tsan")


@triton.jit
def copy3d_kernel(x_ptr, y_ptr, sy, sz):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pz = tl.program_id(2)
    idx = px * sy + py * sz + pz
    tl.store(y_ptr + idx, tl.load(x_ptr + idx) * 2.0)


def run_copy3d(x, y, shape):
    gx, gy, gz = shape
    copy3d_kernel[(gx, gy, gz)](x, y, gy * gz, gz)


def written_indices(shape):
    gx, gy, gz = shape
    sy, sz = gy * gz, gz
    return {
        px * sy + py * sz + pz
        for px in range(gx)
        for py in range(gy)
        for pz in range(gz)
    }


@pytest.mark.parametrize("mode", ENV_MODES)
@pytest.mark.parametrize("shape", MATRIX_SHAPES)
def test_grid_matrix(mode, shape, device, monkeypatch):
    apply_mode(monkeypatch, mode)
    x = torch.arange(1, BUCKET + 1, dtype=torch.float32, device=device)
    y = torch.full((BUCKET,), float("nan"), device=device)
    run_copy3d(x, y, shape)
    written = written_indices(shape)
    for i in range(BUCKET):
        if i in written:
            assert y[i].item() == x[i].item() * 2, (shape, mode, i)
        else:
            assert torch.isnan(y[i]), (shape, mode, i)


def test_dynamic_thread_change_across_launches(device, monkeypatch):
    x = torch.arange(1, BUCKET + 1, dtype=torch.float32, device=device)

    def check(shape):
        y = torch.full((BUCKET,), float("nan"), device=device)
        run_copy3d(x, y, shape)
        written = written_indices(shape)
        assert all(y[i].item() == x[i].item() * 2 for i in written)
        assert all(torch.isnan(y[i]) for i in range(BUCKET) if i not in written)

    # Custom OpenMP enabled -> parsed-empty -> enabled: only the per-launch
    # environment read can distinguish the three phases.
    for phase in ("8", "", "8"):
        monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", phase)
        assert ts_driver._get_openmp_num_threads() == (0 if phase == "" else 8)
        check((1, 1, 1))
        check((4, 1, 1))


def test_hooks_enter_exit_order_and_metadata(device, monkeypatch):
    apply_mode(monkeypatch, "custom8")
    seen = []

    def enter(md):
        seen.append(("enter", md))

    def exit_hook(md):
        seen.append(("exit", md))

    knobs.runtime.launch_enter_hook.add(enter)
    knobs.runtime.launch_exit_hook.add(exit_hook)
    try:
        x = torch.arange(1, BUCKET + 1, dtype=torch.float32, device=device)
        y1 = torch.full((BUCKET,), float("nan"), device=device)
        run_copy3d(x, y1, (1, 1, 1))
        y2 = torch.full((BUCKET,), float("nan"), device=device)
        run_copy3d(x, y2, (4, 1, 1))
    finally:
        knobs.runtime.launch_enter_hook.remove(enter)
        knobs.runtime.launch_exit_hook.remove(exit_hook)

    assert [tag for tag, _ in seen] == ["enter", "exit", "enter", "exit"]
    assert seen[0][1] is seen[1][1]
    assert seen[2][1] is seen[3][1]
    assert seen[0][1] is not seen[2][1]
    assert y1[0].item() == x[0].item() * 2 and torch.isnan(y1[1:]).all()
    assert all(y2[i].item() == x[i].item() * 2 for i in range(4))


@triton.jit
def mode_kernel(x_ptr, y_ptr, n):
    # Dedicated signature for the non-sanitizer capture modes: the per-process
    # launcher variant cache is keyed per signature and environment, so each
    # captured mode must reach the cache-key path through a fresh variant.
    offs = tl.program_id(0)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs) + 1.0)


@triton.jit
def tsan_kernel(x_ptr, y_ptr, n, scale):
    # Dedicated signature for the sanitizer modes: a signature whose launcher
    # variant was already built in-process would be reused without the
    # sanitizer availability check and never reach the build boundary.
    offs = tl.program_id(0)
    tl.store(y_ptr + offs, tl.load(x_ptr + offs) * scale)


def capture_generated_src(monkeypatch, tmp_path, mode, kernel, args):
    apply_mode(monkeypatch, mode)
    cache_dir = tmp_path / "triton-cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache_dir))
    x = torch.arange(1, BUCKET + 1, dtype=torch.float32)
    y = torch.full((BUCKET,), float("nan"))
    tsan = "tsan" in mode

    captured = []
    original = ts_driver._launcher_cache_key

    def spy(src, kernel_obj, omp_num_threads):
        key = original(src, kernel_obj, omp_num_threads)
        captured.append((key, src))
        return key

    monkeypatch.setattr(ts_driver, "_launcher_cache_key", spy)
    if tsan:
        with pytest.raises(Exception, match="LD_PRELOAD"):
            kernel[(1,)](x, y, *args)
    else:
        kernel[(1,)](x, y, *args)
        assert y[0].item() == x[0].item() + 1
    assert len(captured) == 1, "cache key path was not reached"
    key, src = captured[0]
    if not tsan:
        # The compiled artifact must be named by the driver-computed key: the
        # captured source is what was actually built.
        artifacts = sorted(
            p.name
            for p in cache_dir.rglob(LAUNCHER_SO_GLOB)
            if f"_{key[:16]}.so" in p.name
        )
        assert artifacts == [f"__triton_shared_ref_cpu_kernel_launcher_{key[:16]}.so"]
    return key, src


@pytest.mark.parametrize("mode", ["custom8", "ordinary8"])
def test_generated_launcher_c_pragma_omp(mode, monkeypatch, tmp_path):
    _, src = capture_generated_src(monkeypatch, tmp_path, mode, mode_kernel, (BUCKET,))
    assert src.count("#pragma omp") == 1
    expected = CUSTOM8_PRAGMA if mode == "custom8" else ORDINARY8_PRAGMA
    assert expected in src, (mode, expected)
    assert "__TRITON_SHARED_OMP_PARALLEL_FOR__" not in src


def test_generated_launcher_c_pragma_serial(monkeypatch, tmp_path):
    _, src = capture_generated_src(
        monkeypatch, tmp_path, "serial", mode_kernel, (BUCKET,)
    )
    assert "#pragma omp" not in src
    assert "__TRITON_SHARED_OMP_PARALLEL_FOR__" not in src


def test_generated_selection_tsan_only_keeps_plain_pragma(monkeypatch, tmp_path):
    # TSan with custom OpenMP disabled materializes the baseline pragma: the
    # sanitized path is unchanged by the if-clause.
    monkeypatch.setenv("TRITON_SHARED_SANITIZER_TYPE", "tsan")
    monkeypatch.delenv("TRITON_RISCV_OPENMP_THREADS", raising=False)
    assert ts_driver._grid_parallel_pragma() == PLAIN_PRAGMA
    assert ts_driver._OMP_PARALLEL_FOR == PLAIN_PRAGMA
    _, src = capture_generated_src(
        monkeypatch, tmp_path, "tsan", tsan_kernel, (BUCKET, 1.0)
    )
    assert PLAIN_PRAGMA in src
    assert "if(gridX" not in src


def test_generated_selection_custom_omp_precedes_tsan(monkeypatch, tmp_path):
    # With custom OpenMP enabled the custom branch decides the pragma even
    # when a sanitizer is set; the launch still stops at the build boundary.
    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "8")
    assert ts_driver._grid_parallel_pragma() == CUSTOM8_PRAGMA
    _, src = capture_generated_src(
        monkeypatch, tmp_path, "custom8-tsan", tsan_kernel, (BUCKET, 1.0)
    )
    assert src.count("#pragma omp") == 1
    assert CUSTOM8_PRAGMA in src


# Replica of the generated launcher's loop shape (outer product guard and
# collapsed 3-level loop) with the team-count observation in the body.
TEAM_PROBE_TEMPLATE = """\
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
static int g_team = -1;
static void launch(int gridX, int gridY, int gridZ) {
    if (gridX * gridY * gridZ > 0) {
__PROBE_PRAGMA__
        for (int x = 0; x < gridX; x++)
            for (int y = 0; y < gridY; y++)
                for (int z = 0; z < gridZ; z++)
                    if (omp_get_thread_num() == 0)
                        g_team = omp_get_num_threads();
    }
}
int main(int argc, char **argv) {
    launch(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]));
    printf("%d\\n", g_team);
    return 0;
}
"""


def compile_team_probe(tmp_path, name, pragma):
    src_path = tmp_path / f"team_probe_{name}.c"
    bin_path = tmp_path / f"team_probe_{name}"
    src_path.write_text(TEAM_PROBE_TEMPLATE.replace("__PROBE_PRAGMA__", pragma))
    subprocess.check_call(
        ["g++", "-O1", "-fopenmp", str(src_path), "-o", str(bin_path)]
    )
    return bin_path


def run_team_probe(bin_path, grid):
    result = subprocess.run(
        [str(bin_path), *(str(axis) for axis in grid)],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(result.stdout.strip())


def test_singleton_grid_team_is_serialized(monkeypatch, tmp_path):
    # The driver-selected pragma must serialize the exact (1, 1, 1) grid
    # (team of one) while a non-singleton grid keeps a multi-thread team; the
    # same loop with the pre-patch pragma runs the singleton grid on a
    # multi-thread team, so the if-clause is what changes thread selection.
    monkeypatch.setenv("TRITON_RISCV_OPENMP_THREADS", "8")
    candidate = compile_team_probe(
        tmp_path, "candidate", ts_driver._grid_parallel_pragma()
    )
    assert run_team_probe(candidate, (1, 1, 1)) == 1
    assert run_team_probe(candidate, (2, 1, 1)) >= 2

    baseline = compile_team_probe(tmp_path, "baseline", NO_IF_PRAGMA)
    assert run_team_probe(baseline, (1, 1, 1)) >= 2
