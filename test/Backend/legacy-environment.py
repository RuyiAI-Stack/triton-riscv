"""Check legacy selector migration without importing Triton or its plugins."""

# RUN: %PYTHON %s

import os
from pathlib import Path
import subprocess
import tempfile
import venv

script = Path(__file__).resolve().parents[2] / "scripts/migrate-selector.sh"
legacy = "triton_shared"


def register(root, name, group="triton.backends"):
    project = f"{group.replace('.', '_')}_{name}"
    dist = root / f"{project}-1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {project}\nVersion: 1\n"
    )
    (dist / "entry_points.txt").write_text(
        f"[{group}]\n{name} = triton.backends.{name}\n"
    )


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    # Isolate python3 on PATH from the host's installed backend entry points.
    venv.EnvBuilder(with_pip=False).create(root / "venv")
    for in_tree, entries, dirs, requested, expected in (
        (False, ("riscv",), (legacy,), legacy, "riscv"),
        (False, ("riscv", legacy), ("riscv",), legacy, legacy),
        (False, (legacy,), (), legacy, legacy),
        (False, (), ("riscv",), legacy, legacy),
        (True, (legacy,), ("riscv",), legacy, "riscv"),
        (True, ("riscv",), ("riscv", legacy), legacy, legacy),
        (True, ("riscv",), (legacy,), legacy, legacy),
        (True, ("riscv",), (), legacy, legacy),
        (False, ("riscv",), (), "nvidia", "nvidia"),
        (False, ("riscv",), (), None, None),
    ):
        with tempfile.TemporaryDirectory(dir=root) as fixture:
            site = Path(fixture)
            pkg = site / "triton"
            backends = pkg / "backends"
            backends.mkdir(parents=True)
            marker = site / "imported"
            (pkg / "__init__.py").write_text(
                f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
                'raise ImportError("simulated missing native library")\n'
            )
            (backends / "__init__.py").touch()
            for name in dirs:
                (backends / name).mkdir()
            for name in entries:
                register(site, name)
            register(site, legacy, group="unrelated.plugins")

            env = {
                **os.environ,
                "PATH": os.pathsep.join((str(root / "venv/bin"), os.environ["PATH"])),
                "PYTHONPATH": str(site),
                "PYTHON": str(root / "venv/bin/python"),
                "TRITON_BACKENDS_IN_TREE": "1" if in_tree else "0",
            }
            if requested is None:
                env.pop("TRITON_DEFAULT_BACKEND", None)
            else:
                env["TRITON_DEFAULT_BACKEND"] = requested
            result = subprocess.run(
                [
                    "bash",
                    "-eu",
                    "-c",
                    'source "$1"; echo "${TRITON_DEFAULT_BACKEND-unset}"',
                    "bash",
                    str(script),
                ],
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            case = (in_tree, entries, dirs, requested)
            assert result.stdout.strip() == (expected or "unset"), (case, result)
            assert ("deprecated" in result.stderr) == (expected != requested), (
                case,
                result,
            )
            assert not marker.exists(), case

    missing = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'source "$1"; echo "$TRITON_DEFAULT_BACKEND"',
            "sh",
            str(script),
        ],
        env={
            **os.environ,
            "PYTHON": str(root / "missing"),
            "TRITON_DEFAULT_BACKEND": legacy,
        },
        text=True,
        capture_output=True,
        check=True,
    )
    assert missing.stdout.strip() == legacy
    assert "set PYTHON" in missing.stderr
