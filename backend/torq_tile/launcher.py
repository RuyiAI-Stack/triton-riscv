"""Shared launcher, tensor arguments and runner protocol for the RVV driver."""

import ctypes
import struct
import subprocess
import weakref
from dataclasses import dataclass

import torch
from triton.backends.driver import DriverBase

from ..driver import CPUDriver, _ty_to_cpp


class RVVLauncher:
    def __init__(self, src, metadata):
        self.args = [
            (i, src.signature[name])
            for i, name in enumerate(src.fn.arg_names)
            if (i,) not in src.constants
        ]

    def __call__(
        self, x, y, z, stream, function, packed, launch_metadata, enter, exit, *args
    ):
        if enter:
            enter(launch_metadata)
        # Serialize launches sharing this endpoint, including any staging and readback.
        with function.lock:
            arguments = ((args[i], ty) for i, ty in self.args)
            buffers, slots = marshal_arguments(arguments)
            slots.extend((0, size) for size in (x, y, z))
            function.launch(buffers, slots)
        if exit:
            exit(launch_metadata)


class RVVDriver(DriverBase):
    launcher_cls = RVVLauncher

    @staticmethod
    def is_active():
        return False  # activate explicitly alongside existing RISC-V backends

    def get_current_device(self):
        return self  # isolate Triton's in-process cache by execution endpoint

    def get_device_properties(self, device):
        return {"max_shared_mem": 0}

    def get_current_stream(self, device):
        return None

    def get_active_torch_device(self):
        return torch.device("cpu")

    get_benchmarker = CPUDriver.get_benchmarker

    def map_python_to_cpp_type(self, ty):
        return _ty_to_cpp(ty)

    def unload_module(self, module):
        # Triton uses the currently active driver during finalization. A CPU
        # kernel created before switching to RVV has only a bytes sentinel.
        if not isinstance(module, bytes):
            module.close()


_WORD = struct.Struct("<Q")
_PAIR = struct.Struct("<QQ")
_FORMAT = {
    "i1": "?",
    "u1": "?",
    "i8": "b",
    "u8": "B",
    "i16": "h",
    "u16": "H",
    "i32": "i",
    "u32": "I",
    "i64": "q",
    "u64": "Q",
    "fp32": "f",
    "fp64": "d",
}


class RunnerProcess:
    """Exchange one synchronized call at a time with an engine-specific runner."""

    def attach(self, process):
        self.process = process
        self._cleanup = weakref.finalize(self, self._finish, process)

    @staticmethod
    def _finish(process):
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()

    def close(self):
        self._cleanup()

    def _ack(self):
        if self.process.stdout.read(1) != b"K":
            raise RuntimeError("RVV runner stopped before acknowledging the request")

    def launch(self, buffers, encoded):
        if not self._cleanup.alive:
            self._open()
        tx, rx = self.process.stdin, self.process.stdout
        try:
            tx.write(_PAIR.pack(len(buffers), len(encoded)))
            for arg in encoded:
                tx.write(_PAIR.pack(*arg))
            initial = [b.snapshot() for b in buffers]
            for buffer, data in zip(buffers, initial):
                tx.write(_WORD.pack(buffer.padding + buffer.size))
                tx.write(bytes(buffer.padding))
                tx.write(data)
            tx.flush()
            results = []
            for buffer in buffers:
                rx.read(buffer.padding)
                results.append(rx.read(buffer.size))
            self._ack()
        except (OSError, RuntimeError) as exc:
            self.close()
            raise RuntimeError("RVV launch failed") from exc
        for buffer, before, after in zip(buffers, initial, results):
            buffer.update(before, after)


@dataclass
class _Storage:
    base: int
    size: int
    padding: int
    views: list
    writable: bool = False

    def snapshot(self):
        return ctypes.string_at(self.base, self.size)

    def update(self, initial, result):
        if len(result) != self.size:
            raise RuntimeError("short RVV readback")
        if result != initial:
            ctypes.memmove(self.base, result, len(result))
            self.mark_modified()

    def mark_modified(self):
        torch.autograd.graph.increment_version(self.views)


def marshal_arguments(arguments):
    """Preserve PyTorch storage aliasing and offsets across the device transfer."""
    slots, buffers, by_address = [], [], {}
    for value, ty in arguments:
        if not ty.startswith("*"):
            bits = struct.pack("<" + _FORMAT[ty], value).ljust(8, b"\0")
            slots.append((0, _WORD.unpack(bits)[0]))
            continue
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or not value.is_contiguous()
            or value.is_neg()
            or value.is_conj()
            or not value.numel()
        ):
            raise ValueError(
                "RVV pointer arguments require nonempty contiguous CPU tensors"
            )
        storage = value.untyped_storage()
        base, size = storage.data_ptr(), storage.nbytes()
        offset = value.data_ptr() - base
        if base not in by_address:
            if any(base < b.base + b.size and b.base < base + size for b in buffers):
                raise ValueError(
                    "overlapping tensors must share the same PyTorch storage"
                )
            by_address[base] = len(buffers)
            padding = base % 16
            buffers.append(_Storage(base, size, padding, [value]))
        else:
            buffer = buffers[by_address[base]]
            if buffer.size != size:
                raise ValueError("shared storage has inconsistent bounds")
            if all(t is not value for t in buffer.views):
                buffer.views.append(value)
        number = by_address[base]
        # A const pointer can alias a writable pointer to the same storage.
        if not ty.startswith("*k"):
            buffers[number].writable = True
        device_offset = buffers[number].padding + offset
        slots.extend(((number + 1, device_offset), (0, value.numel())))
    return buffers, slots
