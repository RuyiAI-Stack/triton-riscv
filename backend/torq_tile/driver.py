"""RVV launches on RV64 Linux or its qemu-user emulator."""

import ctypes
import weakref
from _ctypes import dlclose
import hashlib
import os
import platform
import subprocess
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

from triton.runtime.cache import get_cache_manager

from ..riscv import RiscvToolchain
from .launcher import RunnerProcess, RVVDriver
from .compiler import TARGET, dependency_key


class _NativeModule:
    def __init__(self, library, lock):
        self.lock = lock
        self.library = ctypes.CDLL(str(library))
        self._unload = weakref.finalize(self, dlclose, self.library._handle)
        self.invoke = self.library.rvv_invoke
        self.invoke.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.invoke.restype = None
        arity = ctypes.c_uint64.in_dll(self.library, "rvv_arg_words").value
        self.words = (ctypes.c_uint64 * arity)()

    def launch(self, buffers, encoded):
        # Inference tensors have no version counter and need no host snapshot.
        tracked = [
            (buf, buf.snapshot())
            for buf in buffers
            if buf.writable and any(not t.is_inference() for t in buf.views)
        ]
        bases = [0] + [buf.base - buf.padding for buf in buffers]
        for i, (number, value) in enumerate(encoded):
            self.words[i] = bases[number] + value
        self.invoke(self.words)
        for buf, before in tracked:
            if buf.snapshot() != before:
                buf.mark_modified()

    def close(self):
        self.invoke = self.library = None
        self._unload()


@lru_cache
def _guest_runner(tools):
    cc = tools.linker()
    key = dependency_key([Path(cc)], repr(tools) + _RUNNER_SOURCE)
    cache = get_cache_manager(key)
    if path := cache.get_file("runner"):
        return Path(path)
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "runner.c"
        source.write_text(_RUNNER_SOURCE, encoding="utf-8")
        exe = Path(temp) / "runner"
        cmd = [cc]
        if "clang" in Path(cc).name:
            cmd.append(f"--target={tools.triple}")
        if tools.sysroot:
            cmd.append(f"--sysroot={tools.sysroot}")
        subprocess.run(
            [
                *cmd,
                "-O2",
                f"-march={tools.march}",
                f"-mabi={tools.mabi}",
                source,
                "-ldl",
                "-o",
                exe,
            ],
            check=True,
        )
        return Path(cache.put(exe.read_bytes(), "runner"))


class _QemuModule(RunnerProcess):
    def __init__(self, library, lock, tools):
        self.lock = lock
        # A dynamic runner and its module must see the target Linux loader.
        sysroot = (
            os.environ.get("QEMU_LD_PREFIX")
            or tools.sysroot
            or subprocess.check_output(
                [tools.linker(), "-print-sysroot"], text=True
            ).strip()
        )
        self.command = [tools.qemu_binary()]
        if tools.qemu_cpu:
            self.command.extend(["-cpu", tools.qemu_cpu])
        if sysroot:
            self.command.extend(["-L", sysroot])
        runner = _guest_runner(tools)
        runner.chmod(runner.stat().st_mode | 0o100)
        self.command.extend([runner, library])
        self._open()

    def _open(self):
        self.attach(
            subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        )
        try:
            self._ack()
        except BaseException:
            self.close()
            raise


class RVVJITDriver(RVVDriver):
    def __init__(self):
        self.tools = RiscvToolchain.from_env()
        self.lock = threading.Lock()
        self.utils = self

    def get_current_target(self):
        return TARGET

    def load_binary(self, name, binary, shared, device):
        cache = get_cache_manager(hashlib.sha256(binary).hexdigest())
        path = Path(cache.get_file("kernel.so") or cache.put(binary, "kernel.so"))
        if platform.machine() == "riscv64":
            module = _NativeModule(path, self.lock)
        else:
            module = _QemuModule(path, self.lock, self.tools)
        return module, module, 0, 0, 1


# Compiled for the target and cached by the driver.
_RUNNER_SOURCE = r"""// Execute the same RV64 shared library used by the native driver under
// qemu-user.
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct {
  uint64_t storage, value;
} Argument;

typedef struct {
  void *data;
  size_t size;
} Buffer;

static int invoke(FILE *reply, void (*kernel)(const uint64_t *), size_t nwords,
                  size_t count) {
  Argument *args = calloc(nwords, sizeof(*args));
  uint64_t *words = calloc(nwords, sizeof(*words));
  Buffer *buffers = calloc(count, sizeof(*buffers));
  int status = 1;
  if ((nwords && (!args || !words)) || (count && !buffers) ||
      fread(args, sizeof(*args), nwords, stdin) != nwords)
    goto done;
  for (size_t i = 0; i < count; ++i) {
    Buffer *b = &buffers[i];
    if (fread(&b->size, sizeof(b->size), 1, stdin) != 1 || !b->size ||
        posix_memalign(&b->data, 64, b->size) ||
        fread(b->data, 1, b->size, stdin) != b->size)
      goto done;
  }
  for (size_t i = 0; i < nwords; ++i) {
    Argument a = args[i];
    if (a.storage > count ||
        (a.storage && a.value >= buffers[a.storage - 1].size))
      goto done;
    words[i] =
        a.value + (a.storage ? (uintptr_t)buffers[a.storage - 1].data : 0);
  }
  kernel(words);
  for (size_t i = 0; i < count; ++i)
    if (fwrite(buffers[i].data, 1, buffers[i].size, reply) != buffers[i].size)
      goto done;
  status = 0;
done:
  if (buffers)
    for (size_t i = 0; i < count; ++i)
      free(buffers[i].data);
  free(buffers);
  free(words);
  free(args);
  return status;
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  // Keep library diagnostics out of the argument stream.
  FILE *reply = fdopen(dup(STDOUT_FILENO), "wb");
  if (!reply || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
    return 1;
  void *module = dlopen(argv[1], RTLD_NOW);
  if (!module) {
    fprintf(stderr, "RVV module: %s\n", dlerror());
    return 1;
  }
  const uint64_t *nwords = dlsym(module, "rvv_arg_words");
  void (*kernel)(const uint64_t *) = dlsym(module, "rvv_invoke");
  if (!nwords || !kernel)
    return 1;
  for (;;) {
    if (fputc('K', reply) == EOF || fflush(reply))
      return 1;
    uint64_t header[2];
    size_t size = fread(header, 1, sizeof(header), stdin);
    if (size == 0 && feof(stdin))
      break;
    if (size != sizeof(header) || header[1] != *nwords || header[0] > *nwords ||
        invoke(reply, kernel, *nwords, header[0]))
      return 1;
  }
  return fclose(reply) || dlclose(module) != 0;
}
"""
