"""M6's torch pass and training loop (scripts/q1_4/m6_torch.py) on small synthetic drafts. tests/test_m6.py runs this module in a
child process with CUDA hidden, because importing a CUDA build of torch commits about 0.9 GB of private memory on Windows. The
CUDA class runs only when M6_CUDA_TESTS=1, inside the GPU time budget. CI runs this module in its torch job."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.q1_4 import m5_guard, m6, m6_torch
from scripts.q1_4.m6_torch import Schedule
from src import transformer
from src.transformer import Spec

SMALL = Spec(champions=40, patches=2, dim=16, layers=2, heads=4, ffn=32)


def drafts(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Role r draws from champions 8r to 8r + 7, so a champion's index modulo 2 is a free label in every role."""
    rng = np.random.default_rng(seed)
    champ = np.concatenate([np.stack([rng.permuted(np.tile(np.arange(8), (n, 1)), axis=1)[:, :2] + 8 * r for r in range(5)], 1)[:, :, k] for k in (0, 1)], 1)
    return champ.astype(np.uint8), rng.integers(0, 2, n)


def label(champ: np.ndarray) -> np.ndarray:
    return 1.0 - 2.0 * (champ % 2)


def triple(champ: np.ndarray, size: float) -> np.ndarray:
    """size times the product of the top, jungle and mid labels, blue minus red. Every pair of picks is uninformative about it."""
    s = label(champ)
    return size * (s[:, 0] * s[:, 1] * s[:, 2] - s[:, 5] * s[:, 6] * s[:, 7])


def outcomes(z: np.ndarray, seed: int) -> np.ndarray:
    return (np.random.default_rng(seed).random(len(z)) < 1 / (1 + np.exp(-z))).astype(np.float32)


def jittered(spec: Spec, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {k: v + rng.normal(0, 0.1, v.shape).astype(np.float32) for k, v in transformer.init(spec, seed).items()}


class Forward:
    device = "cpu"

    def test_torch_matches_the_numpy_forward(self):
        champ, patch = drafts(3_000, 1)
        g = m6_torch.games(champ, patch, np.zeros(len(champ)), np.zeros(len(champ)), self.device)
        for mixer in transformer.MIXERS:
            spec = SMALL._replace(mixer=mixer)
            p = jittered(spec)
            expected = transformer.forward(spec, p, champ, patch)
            self.assertGreater(expected.std(), 0.1)
            for precision, tolerance in (("fp32", 1e-4), ("bf16", 0.15)):
                with self.subTest(mixer=mixer, precision=precision):
                    got = m6_torch.Network(spec, self.device, precision)(m6_torch.tensors(p, self.device), g.champ, g.patch).detach().cpu().numpy()
                    self.assertEqual(got.dtype, np.float32)
                    self.assertLess(np.abs(got - expected).max(), tolerance * max(1.0, float(np.abs(expected).max())))

    def fitted(self, checkpoint=None, poll=lambda: None, relabel=False, **changes):
        spec, s = SMALL._replace(mixer=changes.pop("mixer", "attention")), Schedule(lr=3e-3, epochs=3, batch=256)._replace(**{"precision": "fp32", **changes})
        champ, patch = drafts(4_000, 2)
        va_champ, va_patch = drafts(1_000, 3)
        y_v = outcomes(triple(va_champ, 1.0), 5)
        g = m6_torch.games(champ, patch, np.full(4_000, 0.05), outcomes(triple(champ, 1.0), 4), self.device)
        v = m6_torch.games(va_champ, va_patch, np.full(1_000, 0.05), 1 - y_v if relabel else y_v, self.device)
        return m6_torch.fit(spec, s, g, v, self.device, poll, checkpoint, "f")

    def assertSameBits(self, a: dict, b: dict):
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], k)

    def test_a_repeated_fit_gives_the_same_bits(self):
        self.assertSameBits(self.fitted(precision="bf16")[0], self.fitted(precision="bf16")[0])

    def test_an_interrupted_fit_resumes_to_the_same_bits(self):
        whole, history, _ = self.fitted()
        with tempfile.TemporaryDirectory() as t:
            path, calls = Path(t) / "x.pt", []

            def stop_once():
                calls.append(0)
                if len(calls) in (8, 30):
                    raise m5_guard.Interrupt("test")
            for _ in range(2):
                with self.assertRaises(m5_guard.Interrupt):
                    self.fitted(path, stop_once)
                self.assertTrue(path.exists())
            resumed, history2, info = self.fitted(path, stop_once)
            self.assertFalse(path.exists(), "a finished fit leaves no checkpoint")
        self.assertEqual(info["resumed"], 2)
        self.assertSameBits(whole, resumed)
        self.assertEqual([r["step"] for r in history], [r["step"] for r in history2])
        self.assertEqual(history[-1], history2[-1])

    def test_validation_outcomes_never_reach_the_parameters(self):
        self.assertSameBits(self.fitted()[0], self.fitted(relabel=True)[0])


class CpuTraining(Forward, unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        m6_torch.setup("cpu")

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def learned(self, mixer: str, size: float, n: int = 60_000):
        """(validation gain over the offset, the gain of the true effect) after training on a planted three-champion effect.
        The offset is a constant and the drafts carry no other signal."""
        spec, s = SMALL._replace(mixer=mixer), Schedule(lr=5e-3, epochs=5, batch=512, weight_decay=0.1, precision="fp32")
        champ, patch = drafts(n, 6)
        va_champ, va_patch = drafts(30_000, 7)
        z = triple(va_champ, size)
        y = outcomes(z, 9)
        g = m6_torch.games(champ, patch, np.zeros(n), outcomes(triple(champ, size), 8), "cpu")
        v = m6_torch.games(va_champ, va_patch, np.zeros(len(y)), y, "cpu")
        params, history, _ = m6_torch.fit(spec, s, g, v, "cpu")
        nll = np.logaddexp(0, np.where(y == 1, -z, z))
        return history[-1], float(np.log(2) - nll.mean()), spec, params

    def test_attention_learns_a_three_champion_effect_that_the_pair_control_cannot(self):
        last, best, spec, params = self.learned("attention", 1.0)
        self.assertGreater(best, 0.05)
        self.assertGreater(last["validation_gain"], 0.6 * best)
        champ, patch = drafts(500, 11)
        swapped = np.concatenate([champ[:, 5:], champ[:, :5]], 1)
        f, g = (transformer.forward(spec, params, c, patch) for c in (champ, swapped))
        self.assertGreater(np.abs(f).max(), 0.5)
        self.assertLess(np.abs(f + g).max(), 1e-4, "the trained network is antisymmetric in single precision")
        self.assertLess(self.learned("pairs", 1.0)[0]["validation_gain"], 0.1 * best)

    def test_without_an_effect_nothing_large_is_invented(self):
        last, *_ = self.learned("attention", 0.0, n=30_000)
        self.assertLess(last["rms_f"], 0.35)
        self.assertLess(last["validation_gain"], 0.001)


@unittest.skipUnless(os.environ.get("M6_CUDA_TESTS") == "1" and torch.cuda.is_available(), "CUDA cases run only on request (M6_CUDA_TESTS=1)")
class Cuda(Forward, unittest.TestCase):
    device = "cuda"

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(m6_torch.Meter(m6.OUT / "gpu_budget.json", m6.GPU_BUDGET, "CUDA tests"))
        m6_torch.setup("cuda")


if __name__ == "__main__":
    unittest.main()
