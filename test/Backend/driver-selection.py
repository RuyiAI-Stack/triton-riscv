"""Check RISC-V driver selection independently of the CI machine's architecture."""

# RUN: %PYTHON %s

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import triton.backends
from triton.backends.riscv.driver import CPUDriver


class DriverSelectionTest(unittest.TestCase):
    def setUp(self):
        self.env = self.enter_patch(patch.dict(os.environ))
        self.env.pop("TRITON_DEFAULT_BACKEND", None)
        self.machine = self.enter_patch(
            patch("platform.machine", return_value="riscv64")
        )
        self.registry = self.enter_patch(
            patch.dict(triton.backends.backends, {}, clear=True)
        )
        self.gpu = Mock(return_value=False)
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=self.gpu))
        self.enter_patch(patch.dict(sys.modules, {"torch": torch}))

    def enter_patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def test_missing_or_incomplete_generic_driver(self):
        for entry in (
            None,
            object(),
            SimpleNamespace(driver=None),
            SimpleNamespace(driver=object()),
            SimpleNamespace(driver=SimpleNamespace(is_active=False)),
        ):
            with self.subTest(entry=entry):
                if entry is not None:
                    self.registry["cpu"] = entry
                self.assertTrue(CPUDriver.is_active())

    def test_generic_driver_precedence(self):
        probe = Mock(return_value=True)
        self.registry["cpu"] = SimpleNamespace(driver=SimpleNamespace(is_active=probe))
        self.assertFalse(CPUDriver.is_active())
        self.gpu.assert_not_called()
        probe.return_value = False
        self.assertTrue(CPUDriver.is_active())
        self.assertEqual(probe.call_count, 2)

    def test_gpu_precedence(self):
        self.gpu.return_value = True
        self.assertFalse(CPUDriver.is_active())

    def test_without_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            self.assertTrue(CPUDriver.is_active())

    def test_inactive_cpu_defers_to_gpu(self):
        self.gpu.return_value = True
        self.registry["cpu"] = SimpleNamespace(
            driver=SimpleNamespace(is_active=lambda: False)
        )
        self.assertFalse(CPUDriver.is_active())

    def test_active_cpu_precedes_gpu(self):
        self.gpu.return_value = True
        self.registry["cpu"] = SimpleNamespace(
            driver=SimpleNamespace(is_active=lambda: True)
        )
        self.assertFalse(CPUDriver.is_active())
        self.gpu.assert_not_called()

    def test_failed_gpu_probe_leaves_cpu_available(self):
        self.gpu.side_effect = RuntimeError("GPU runtime unavailable")
        self.assertTrue(CPUDriver.is_active())

    def test_generic_cpu_probe_failure_is_visible(self):
        probe = Mock(side_effect=RuntimeError("CPU probe failed"))
        self.registry["cpu"] = SimpleNamespace(driver=SimpleNamespace(is_active=probe))
        with self.assertRaisesRegex(RuntimeError, "CPU probe failed"):
            CPUDriver.is_active()

    def test_x86_auto_selection(self):
        self.machine.return_value = "x86_64"
        self.assertFalse(CPUDriver.is_active())
        self.gpu.assert_not_called()

    def test_explicit_selection(self):
        self.env["TRITON_DEFAULT_BACKEND"] = "riscv"
        self.machine.return_value = "x86_64"
        self.gpu.return_value = True
        self.registry["cpu"] = SimpleNamespace(
            driver=SimpleNamespace(is_active=Mock(return_value=True))
        )
        self.assertTrue(CPUDriver.is_active())
        self.machine.assert_not_called()
        self.registry["cpu"].driver.is_active.assert_not_called()
        self.gpu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
