"""The RISC-V backend for Triton.

Triton's TRITON_PLUGIN_DIRS support installs this directory as
``triton.backends.riscv``: it symlinks it into the Triton package,
registers the matching ``triton.backends`` entry point, links the C++ plugin
into libtriton.so, and copies the triton-shared-opt executable into ``bin/``.
The modules here use relative imports, so they work under that name.
"""

from ._compat import install_import_alias

install_import_alias(__name__)
