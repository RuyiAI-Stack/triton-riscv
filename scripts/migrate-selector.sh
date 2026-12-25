# Source from the development environment. Wheel-only callers use the Triton
# selector alias directly. A separate legacy provider always owns its name.
if [[ ${TRITON_DEFAULT_BACKEND:-} == triton_shared ]]; then
  _selector_python=${PYTHON:-python3}
  if _selector_result=$("$_selector_python" - <<'PY'
import os
import sys
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path

if os.environ.get("TRITON_BACKENDS_IN_TREE") == "1":
    package = find_spec("triton")
    paths = package.submodule_search_locations if package else None
    backends = PathFinder.find_spec("triton.backends", paths) if paths else None
    roots = backends.submodule_search_locations if backends else ()
    names = {name for root in roots for name in ("riscv", "triton_shared")
             if (Path(root) / name).is_dir()}
else:
    from importlib.metadata import entry_points

    names = {entry.name for entry in entry_points(group="triton.backends")}

if "triton_shared" not in names:
    if "riscv" in names:
        print("riscv")
    else:
        print(f"No RISC-V provider visible to {sys.executable}. Activate the intended "
              "venv or install the Triton-RISCV wheel there.", file=sys.stderr)
PY
  ); then
    if [[ $_selector_result == riscv ]]; then
      echo "TRITON_DEFAULT_BACKEND=triton_shared is deprecated; using riscv." >&2
      export TRITON_DEFAULT_BACKEND=riscv
    fi
  else
    echo "Cannot inspect Triton registrations with $_selector_python. Activate the intended venv or set PYTHON to its interpreter." >&2
  fi
  unset _selector_python _selector_result
fi
