"""The PyTorch data pass of M5 (scripts/q1_4/m5_torch.py) against LR3's CPU pass (src/logistic.loss_grad), with
§9.4's tolerances: F within 1e-12 relative, each gradient component within 1e-10 relative plus 1e-14 absolute,
and two passes bit-identical. CI has no torch, so those classes skip; the CUDA class also skips without CUDA."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_4 import m5_torch
from src import logistic
from src.logistic import Layout, Problem
from tests.test_logistic import world

try:
    import torch
except ImportError:
    torch = None

F_TOLERANCE, RELATIVE, ABSOLUTE = 1e-12, 1e-10, 1e-14


def problem(blocks, distinct, seed):
    layout = Layout(2, 12)
    champ, patch, offset, y = world(3_000, layout, seed, distinct=distinct)
    penalty = np.random.default_rng(seed).uniform(0.5, 2.0, layout.size)
    return Problem(layout, blocks, champ, patch, offset, y, penalty)


class Module(unittest.TestCase):
    def test_importing_the_module_never_imports_torch(self):
        tree = ast.parse(Path(m5_torch.__file__).read_text(encoding="utf-8"))
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [a.name for n in top for a in n.names] + [n.module for n in top if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any(name and name.split(".")[0] == "torch" for name in names), names)


class Agreement:
    device = "cpu"

    def check(self, pr, chunk):
        theta = np.random.default_rng(3).normal(0.0, 0.5, pr.layout.size)
        f, g = logistic.loss_grad(pr, theta)
        dp = m5_torch.DevicePass(pr, self.device, chunk=chunk)
        f1, g1 = dp(theta)
        f2, g2 = dp(theta)
        self.assertLessEqual(abs(f1 - f) / abs(f), F_TOLERANCE)
        self.assertLessEqual(float(np.max(np.abs(g1 - g) / (RELATIVE * np.abs(g) + ABSOLUTE))), 1.0)
        self.assertEqual(f1, f2, "two passes give the same F bits")
        np.testing.assert_array_equal(g1, g2, "and the same gradient bits")
        self.assertEqual(g1.dtype, np.float64)

    def test_matches_the_cpu_pass_for_every_model(self):
        for name, blocks in logistic.MODELS.items():
            with self.subTest(model=name):
                self.check(problem(blocks, True, 4), chunk=700)

    def test_lanes_with_equal_codes_read_nothing(self):
        pr = problem(logistic.MODELS["LR3"], False, 5)
        self.assertTrue((pr.champ[:, :5] == pr.champ[:, 5:]).any(), "some lanes hold equal codes")
        self.check(pr, chunk=1 << 20)


@unittest.skipIf(torch is None, "torch is not installed")
class CpuDevice(Agreement, unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_check_reports_versions(self):
        out = m5_torch.check("cpu")
        self.assertEqual(out["torch"], torch.__version__)
        self.assertEqual(out["cuda_available"], torch.cuda.is_available())
        self.assertTrue(m5_torch.available("cpu"))
        self.assertEqual(m5_torch.available("cuda"), torch.cuda.is_available())

    def test_device_memory_is_reported_only_on_cuda(self):
        self.assertIsNone(m5_torch.DevicePass(problem(logistic.MODELS["LR1"], True, 6), "cpu").peak_mb())


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
class CudaDevice(Agreement, unittest.TestCase):
    device = "cuda"


if __name__ == "__main__":
    unittest.main()
