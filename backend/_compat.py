"""Import compatibility for the RISC-V wheel during the provider rename."""

import importlib
import importlib.util
import sys
import warnings


class _RenamedModule:
    def __init__(self, canonical):
        self.canonical = canonical

    def create_module(self, spec):
        return None

    def get_code(self, fullname):
        spec = importlib.util.find_spec(self.canonical)
        return spec.loader.get_code(self.canonical)

    def exec_module(self, module):
        if module.__name__.startswith("triton.backends.triton_shared"):
            warnings.warn(
                "Use triton.backends.riscv instead of triton.backends.triton_shared",
                DeprecationWarning,
                stacklevel=2,
            )
        sys.modules[module.__name__] = importlib.import_module(self.canonical)


class _ProviderImports:
    def __init__(self, package):
        self.package = package
        self.name = package.rsplit(".", 1)[-1]
        self.alias = "triton_shared" if self.name == "riscv" else "riscv"
        self.prefix = f"triton.backends.{self.alias}"

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.prefix and not fullname.startswith(self.prefix + "."):
            return None
        # Discovery must finish before resolving an absent name.
        backends_mod = sys.modules.get("triton.backends")
        registry = (
            vars(backends_mod).get("backends") if backends_mod is not None else None
        )
        if registry is None or self.alias in registry:
            return None
        canonical = self.package + fullname[len(self.prefix) :]
        spec = importlib.util.find_spec(canonical)
        if spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname,
            _RenamedModule(canonical),
            is_package=spec.submodule_search_locations is not None,
        )


def install_import_alias(package):
    # Only the two wheel layouts participate. Source-tree imports do not.
    if package in ("triton.backends.riscv", "triton.backends.triton_shared"):
        if not any(
            isinstance(finder, _ProviderImports) and finder.package == package
            for finder in sys.meta_path
        ):
            sys.meta_path.insert(0, _ProviderImports(package))
