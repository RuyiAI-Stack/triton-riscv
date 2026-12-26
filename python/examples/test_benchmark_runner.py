"""Check output handling in the aggregate benchmark CLI."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def runner(tmp_path):
    """Isolate discovery from the real benchmark scripts."""
    source = Path(__file__).resolve().parents[1] / "performance" / "run_all.py"
    script = tmp_path / "python" / "performance" / source.name
    script.parent.mkdir(parents=True)
    return shutil.copyfile(source, script)


def _run(runner, report, *cases):
    return subprocess.run(
        [sys.executable, str(runner), *cases, "--csv", str(report)],
        capture_output=True,
        text=True,
    )


def test_missing_case_preserves_report(runner, tmp_path):
    """A typo must not discard results, even with a valid case selected."""
    (runner.parent / "test_performance_vec_add.py").touch()
    report = tmp_path / "results.csv"
    previous = b"case,status\r\nvec_add,PASS\r\n"
    report.write_bytes(previous)

    result = _run(runner, report, "vec_add", "softamx")

    assert result.returncode == 2
    assert "test_performance_softamx.py" in result.stderr
    assert report.read_bytes() == previous


def test_empty_discovery_leaves_output_absent(runner, tmp_path):
    """An empty benchmark directory must not create an empty report."""
    (runner.parent / "test_performance_not_a_script.py").mkdir()
    report = tmp_path / "new" / "results.csv"
    result = _run(runner, report)

    assert result.returncode == 2
    assert "No benchmark scripts found" in result.stderr
    assert not report.parent.exists()


def test_valid_selection_starts_fresh_report(runner, tmp_path):
    """The first selected script should append to an empty file."""
    (runner.parent / "test_performance_sample.py").write_text(
        "import os\n"
        "with open(os.environ['TRITON_RISCV_BENCH_CSV'], 'a') as f:\n"
        "    f.write('case,status\\nsample,PASS\\n')\n"
    )
    report = tmp_path / "results.csv"
    report.write_text("case,status\nold,PASS\n")

    result = _run(runner, report, "sample")

    assert result.returncode == 0, result.stderr
    assert report.read_text() == "case,status\nsample,PASS\n"
