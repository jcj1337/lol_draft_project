"""The PyTorch data pass of M5 (scripts/q1_4/m5_torch.py) against LR3's CPU pass (src/logistic.loss_grad), with
§9.4's tolerances: F within 1e-12 relative, each gradient component within 1e-10 relative plus 1e-14 absolute,
and two passes bit-identical. The CUDA class skips without CUDA. tests/test_m5_torch.py runs this module in a
child process, because importing a CUDA build of torch commits about 0.9 GB of private memory on Windows."""
from __future__ import annotations

import unittest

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


class Penalties:
    device = "cpu"

    def test_with_penalty_equals_a_new_pass_and_shares_the_games(self):
        pr = problem(logistic.MODELS["LR3"], True, 7)
        theta = np.random.default_rng(8).normal(0.0, 0.5, pr.layout.size)
        dp = m5_torch.DevicePass(pr, self.device)
        other = np.random.default_rng(9).uniform(0.1, 3.0, pr.layout.size)
        shared = dp.with_penalty(other)
        f1, g1 = shared(theta)
        f2, g2 = m5_torch.DevicePass(pr._replace(penalty=other), self.device)(theta)
        self.assertEqual(f1, f2)
        np.testing.assert_array_equal(g1, g2)
        self.assertEqual(shared.champ.data_ptr(), dp.champ.data_ptr(), "the games are not copied")
        self.assertEqual(dp(theta)[0], m5_torch.DevicePass(pr, self.device)(theta)[0], "the original keeps its penalty")


@unittest.skipIf(torch is None, "torch is not installed")
class CpuPenalties(Penalties, unittest.TestCase):
    pass


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
class CudaPenalties(Penalties, unittest.TestCase):
    device = "cuda"


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA unavailable")
class CudaStudy(unittest.TestCase):
    """A checkpoint D fit on CUDA (scripts/q1_4/m5_d.Study) on synthetic games: its record says cuda, and its final checks
    (CPU rescoring within 1e-12, D-120's bound at the final point, bit-identical GPU passes, D-119's certificate) pass."""

    def test_a_gpu_fit_passes_its_cpu_verification(self):
        import tempfile
        import types
        from pathlib import Path
        from scripts.q1_4 import m5, m5_d, tune
        from tests.test_m5 import shared
        _, s, ref = shared()
        with tempfile.TemporaryDirectory() as tmp:
            cx = types.SimpleNamespace(log=lambda *_: None, hard=[])
            sc = m5_d.Scope("t", s, ref, tune.Store(Path(tmp)), "full", {})
            st = m5_d.Study(cx, sc, gpu=True)
            fam = m5_d.Family("M51", "spectral", st.m51_start, None, 0.0)
            cfg = m5.Config("M51", k=2)
            phi, r = st.final(fam, cfg)
            self.assertEqual(r["device"], "cuda")
            out = st.verify(cfg, phi, r, "gpu fit", certify=True, allow_cap=True)
            st.release()
        self.assertIn("cpu_rescore", out)
        self.assertLessEqual(out["cpu_rescore"]["relative"], 1e-12)
        failed = [c["check"] for c in out["checks"] if not c["ok"]]
        self.assertEqual(failed, [])
        self.assertEqual(cx.hard, out["checks"])


if __name__ == "__main__":
    unittest.main()
