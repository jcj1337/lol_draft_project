"""The M5 harness (scripts/q1_4/m5.py) on synthetic drafts: configurations, penalties, starts, fits with their
records, mid-fit checkpoints, training-subset isolation, the residual empirical Bayes, Adam's minibatch
gradient and an end-to-end smoke run of every stage and the report on a P0 arrays directory whose test-fold
outcomes are 7 (tests/test_logistic.p0_arrays).

Expected values come from the brief (docs/research/Q1.4_M5.md §4.7, §5.4, §7.7, §9.6, §9.7) written out here,
from M5.0's compression (scripts/q1_4/svd.compress), from LR3's pass, and from the pooled counting control."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import nll
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, pooled, svd, tune
from scripts.q1_4 import spectral as sp
from src import logistic, lowrank
from src.logistic import GROUPS, Layout
from tests.test_logistic import p0_arrays, synthetic_data
from tests.test_lowrank import centre2, planted

LR3 = logistic.MODELS["LR3"]
_SHARED = {}


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def lane(g):
    return GROUPS[g][0] == GROUPS[g][1]


def reference_tau2(data):
    return counting.tau2(counting.count(*data.train, data.shape), 50.0)


def shared():
    """A setup on tests/test_logistic.synthetic_data(6000), Layout(2, 12), and its LR3 at the selected penalties."""
    if not _SHARED:
        data = synthetic_data(6000, seed=41)
        s = m5.make_setup(data, reference_tau2(data), 1)
        theta, r = tune.fit(s.base, "LR3", m5.SELECTED, tune.counting_start(s.base, "LR3"), None, "counting")
        _SHARED.update(data=data, s=s, ref=m5.Reference(theta, "lr3", s.games_sha))
    return _SHARED["data"], _SHARED["s"], _SHARED["ref"]


def truncation(M, r):
    U, s, Vt = np.linalg.svd(M)
    return (U[:, :r] * s[:r]) @ Vt[:r]


class Configurations(unittest.TestCase):
    def test_legal_grid_illegal_cases_and_keys(self):
        legal = ([m5.Config("M51", k=k, eF=e, eS=-e) for k in m5.KS for e in (-1, 0, 1)]
                 + [m5.Config("M52", eR=e, eT=t, eS=e) for e in (-1, 0, 1) for t in (-1, -2, -3, -4)]
                 + [m5.Config("M52F", k=k, eF=1, eR=e) for k in m5.KS for e in (-8, 0, 8)])
        for cfg in legal:
            self.assertEqual(m5.check_config(cfg), cfg)
            self.assertEqual(m5.parse_key(m5.config_key(cfg)), cfg, "parse_key inverts config_key")
        self.assertEqual(len({m5.config_key(c) for c in legal}), len(legal), "keys are unique")
        self.assertEqual(m5.config_key(m5.Config("M51", k=8)), "M51_k8_F+0_S+0")
        self.assertEqual(m5.config_key(m5.Config("M52", eT=-2)), "M52_R+0_T-2_S+0")
        self.assertEqual(m5.config_key(m5.Config("M52F", k=8)), "M52F_k8_F+0_R+0_S+0")
        self.assertEqual(m5.TAU_GRID, {"full": (-1, -2, -3, -4), "pilot": (0, -1, -2, -3)})
        m5.check_config(m5.Config("M52", eT=0), "pilot")
        illegal = [(m5.Config("M53", k=8), "full"), (m5.Config("M51", k=3), "full"), (m5.Config("M51"), "full"),
                   (m5.Config("M52F", k=64), "full"), (m5.Config("M52", k=8, eT=-2), "full"), (m5.Config("M52", eT=0), "full"),
                   (m5.Config("M52", eT=-4), "pilot"), (m5.Config("M51", k=8, eR=1), "full"), (m5.Config("M51", k=8, eT=-1), "full"),
                   (m5.Config("M52", eF=1, eT=-2), "full"), (m5.Config("M52F", k=8, eT=-1), "full"),
                   (m5.Config("M51", k=8, eS=9), "full"), (m5.Config("M52F", k=8, eR=-9), "full"),
                   (m5.Config("M51", k=8, eF=1.0), "full"), (m5.Config("M51", k=8), "medium")]
        for cfg, scale in illegal:
            with self.subTest(cfg=cfg, scale=scale), self.assertRaises(ValueError):
                m5.check_config(cfg, scale)
        for bad in ("M51_k8_F+0", "M51_k8_S+0_F+0", "M52_R0_T-2_S+0", "LR3_k8_F+0_S+0", "M51_k8_F+0_S+0_x"):
            with self.subTest(key=bad), self.assertRaises(ValueError):
                m5.parse_key(bad)

    def test_spec_for_sets_each_penalty_from_the_setup(self):
        _, s, _ = shared()
        lam = np.asarray(s.base.pen["group_lambda"])
        K = s.seen.sum(1)
        spec = m5.spec_for(s, m5.Config("M51", k=4, eF=1, eS=-1))
        self.assertEqual((spec.form, spec.k), ("lowrank", 4))
        self.assertEqual(spec.strength_lambda, 0.5 * 12.5)
        np.testing.assert_allclose(spec.gamma, [2 * np.sqrt(2 * lam[g]) if g < 5 else 2 * np.sqrt(lam[g]) for g in range(25)], rtol=1e-15)
        np.testing.assert_array_equal(spec.mu, 0.0)

        spec = m5.spec_for(s, m5.Config("M52", eR=1, eT=-2))
        mu = 2 * lam
        tau = [0.25 * (np.sqrt(K[a]) + np.sqrt(K[b])) / np.sqrt(mu[g]) for g, (a, b, _) in enumerate(GROUPS)]
        self.assertEqual((spec.form, spec.k, spec.strength_lambda), ("convex", 0, 12.5))
        np.testing.assert_allclose(spec.mu, mu, rtol=1e-15)
        np.testing.assert_allclose(spec.gamma / spec.mu, tau, rtol=1e-14)
        self.assertEqual(s.info["mu_source"], "lambda_eb", "until checkpoint D, mu^EB is lambda^EB")

        spec = m5.spec_for(s, m5.Config("M52F", k=8, eF=-1, eR=-1))
        np.testing.assert_allclose(spec.gamma, [0.5 * np.sqrt(2 * lam[g]) if g < 5 else 0.5 * np.sqrt(lam[g]) for g in range(25)], rtol=1e-15)
        np.testing.assert_allclose(spec.mu, 0.5 * lam, rtol=1e-15)


class Starts(unittest.TestCase):
    def test_spectral_start_is_the_balanced_truncation_and_m50_compression(self):
        data, s, ref = shared()
        layout = s.base.layout
        for form, k in (("lowrank", 2), ("factorized", 3)):
            spec = lowrank.make_spec(layout, form, k, s.seen, 12.5, np.ones(25), np.ones(25))
            phi, info = m5.spectral_start(spec, ref)
            self.assertEqual(info, {"kind": "spectral", "key": "lr3", "games_sha": s.games_sha,
                                    "theta_sha256": info["theta_sha256"]})
            L, R = lowrank.decompose(spec, phi)
            np.testing.assert_array_equal(R, 0.0, "R = 0")
            compressed = ref.theta.copy()
            for g, (a, b, _) in enumerate(GROUPS):
                r = 2 * k if lane(g) else k
                expected = truncation(centre2(sp.table(layout, ref.theta, g), s.seen[a], s.seen[b]), r)
                self.assertLess(np.abs(L[g] - expected).max(), 1e-10, f"{form} group {g}")
                rows, cols = np.flatnonzero(s.seen[a]), np.flatnonzero(s.seen[b])
                T = svd.compress(sp.table(layout, ref.theta, g), np.ones((12, 12)), rows, cols, k, lane(g), weighted=False)["table"]
                compressed = sp.put_table(layout, compressed, g, T)
            self.assertLess(lowrank.balance(spec, phi).max(), 1e-10, f"{form}: balanced")
            tr = data.train
            z = logistic.logits(layout, LR3, lowrank.theta(spec, phi), tr.champ, tr.patch, s.base.counts.alpha[tr.platform])
            zc = logistic.logits(layout, LR3, compressed, tr.champ, tr.patch, s.base.counts.alpha[tr.platform])
            self.assertLess(np.abs(z - zc).max(), 1e-10, f"{form}: M5.0's unweighted compression on training games")

    def test_zero_factors_are_stationary_and_random_starts_are_keyed(self):
        _, s, ref = shared()
        for form in ("lowrank", "factorized"):
            spec = m5.spec_for(s, m5.Config("M51", k=2) if form == "lowrank" else m5.Config("M52F", k=2))
            phi = lowrank.pack(spec, ref.theta[:s.base.layout.strength_size])
            _, grad = lowrank.objective(spec, lowrank.cpu_pass(m5.train_problem(s, spec)), phi)
            np.testing.assert_array_equal(lowrank.parts(spec, grad)[1], 0.0, f"{form}: the factor gradient at zero factors is exactly 0")
        spec = m5.spec_for(s, m5.Config("M51", k=2))
        a, info = m5.random_start(spec, ref, 1)
        b, _ = m5.random_start(spec, ref, 1)
        c, _ = m5.random_start(spec, ref, 2)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(info["kind"], "random1")
        f_a, f_c = lowrank.parts(spec, a)[1], lowrank.parts(spec, c)[1]
        self.assertFalse(np.any(f_a == f_c), "another seed gives other factors")
        self.assertAlmostEqual(float(f_a.std()), m5.RANDOM_SCALE, delta=0.1 * m5.RANDOM_SCALE)
        np.testing.assert_array_equal(lowrank.parts(spec, a)[0], lowrank.parts(spec, m5.spectral_start(spec, ref)[0])[0],
                                      "the strengths are the spectral start's")


class Fits(unittest.TestCase):
    """On a world this small (4,800 training games for 3,720 coefficients) the restart check sits at the drift of
    weakly determined directions: its first round moved validation by 1.9e-10 to 4.4e-9 across the configurations
    measured here while F moved by about 1e-15 per game, and a second round moved it by under 3e-10. These tests
    use the best-determined configurations: a rank cap that cannot bind (k = 16 > K = 12, certified) and, for the
    hybrids, the residual ridge doubled (eR = +1)."""

    def test_each_family_converges_with_its_provenance_restart_check_and_diagnostics(self):
        data, s, ref = shared()
        va = data.validation
        fits = {}
        for cfg in (m5.Config("M51", k=16), m5.Config("M52", eR=1, eT=-2), m5.Config("M52F", k=16, eR=1)):
            spec = m5.spec_for(s, cfg)
            start = m5.from_lowrank(spec, *fits["M51"]) if cfg.family == "M52F" else m5.spectral_start(spec, ref)
            phi, r = m5.fit(s, spec, m5.config_key(cfg), *start)
            fits[cfg.family] = (phi, r)
            self.assertNotEqual(r["status"], 1, f"{cfg.family}: not stopped by the pass cap")
            self.assertEqual(r["key"], f"{m5.config_key(cfg)}_{start[1]['kind']}_tight")
            self.assertEqual(r["start_info"], start[1])
            self.assertEqual((r["games"], r["games_sha"], r["resumed"]), (len(data.train.y), s.games_sha, False))
            self.assertEqual(r["spec"]["form"], m5.FAMILIES[cfg.family])
            self.assertEqual(r["spec"]["sha256"], m5.spec_sha(spec))
            for field in ("passes", "seconds", "seconds_per_pass", "f", "f_per_game", "grad_norm", "trace", "finished_at",
                          "data_pass_seconds_per_pass", "maps_seconds_per_pass", "message", "iterations"):
                self.assertIn(field, r)
            self.assertEqual(set(r["diagnostics"]), {"certificate", "balance", "ranks", "grad_norm", "f_per_game"})
            z = logistic.logits(s.base.layout, LR3, lowrank.theta(spec, phi), va.champ, va.patch, s.base.counts.alpha[va.platform])
            self.assertAlmostEqual(r["validation"], float(nll(z, va.y).mean()), places=14)
            self.assertAlmostEqual(r["f"], lowrank.objective(spec, lowrank.cpu_pass(m5.train_problem(s, spec)), phi)[0], delta=1e-9 * r["f"])
            check, _ = m5.restart(s, spec, phi, r)
            self.assertTrue(check["ok"], f"{cfg.family}: restart check, validation moved {check['validation_change']:.2e}")
        self.assertEqual(fits["M52F"][1]["start_info"]["kind"], "from_lowrank")
        self.assertLessEqual(fits["M52F"][1]["f"], fits["M51"][1]["f"], "M5.2F nests M5.1: its objective cannot be higher")

    def test_checkpoint_resume_and_store(self):
        _, s, ref = shared()
        cfg = m5.Config("M51", k=16)
        spec = m5.spec_for(s, cfg)
        start = m5.spectral_start(spec, ref)
        n = len(s.base.data.train.y)
        _, whole = m5.fit(s, spec, m5.config_key(cfg), *start)
        with tempfile.TemporaryDirectory() as tmp:
            store = tune.Store(Path(tmp))
            key = m5.fit_key(m5.config_key(cfg), "spectral", None)
            original, calls = m5.Trace.point, []

            def interrupted(trace, phi, final=False):
                calls.append(1)
                if len(calls) > 12:
                    raise RuntimeError("interrupted")
                return original(trace, phi, final)

            with mock.patch.object(m5.Trace, "point", interrupted), self.assertRaises(RuntimeError):
                m5.fit(s, spec, m5.config_key(cfg), *start, store=store, checkpoint_every=5)
            self.assertIsNone(store.record(key), "an interrupted fit is not a saved fit")
            saved = m5.partial(store, key)
            self.assertIsNotNone(saved, "the checkpoint exists and its SHA-256 matches")
            self.assertEqual(saved[0]["iteration"], 10)
            self.assertEqual(saved[0]["spec_sha256"], m5.spec_sha(spec))

            phi, r = m5.fit(s, spec, m5.config_key(cfg), *start, store=store, checkpoint_every=5)
            self.assertTrue(r["resumed"])
            self.assertEqual(r["resumed_from_iteration"], 10)
            self.assertTrue(r["restart"]["ok"], "a resumed fit gets the restart check")
            self.assertGreater(r["passes"], saved[0]["passes"])
            self.assertLessEqual(abs(r["f"] - whole["f"]) / n, 1e-9, "the resumed fit reaches the uninterrupted fit's F")
            self.assertIsNone(m5.partial(store, key), "the checkpoint is dropped once the fit is stored")
            got = store.record(key)
            self.assertIsNotNone(got)
            np.testing.assert_array_equal(store.theta(key), phi)

            other = m5.spec_for(s, m5.Config("M51", k=16, eF=1))
            m5.put_partial(store, key, {**saved[0], "spec_sha256": m5.spec_sha(other)}, saved[1])
            store_key = store.root / f"{key}.json"
            store_key.unlink()
            _, r2 = m5.fit(s, spec, m5.config_key(cfg), *start, store=store, checkpoint_every=5)
            self.assertFalse(r2["resumed"], "a checkpoint of another spec is ignored")

            np.save(store.root / f"{key}.npy", np.zeros(3))
            self.assertIsNone(store.record(key), "a fit whose theta no longer matches its SHA-256 is missing")
            m5.put_partial(store, key, saved[0], saved[1])
            with open(store.root / f"{key}.partial.npy", "ab") as f:
                f.write(b"x")
            self.assertIsNone(m5.partial(store, key), "a checkpoint whose phi no longer matches its SHA-256 is missing")


class Protocol(unittest.TestCase):
    def test_a_failed_restart_round_runs_on_and_checks_again(self):
        _, s, ref = shared()
        cfg = m5.Config("M51", k=16)
        spec = m5.spec_for(s, cfg)
        phi, r = m5.fit(s, spec, m5.config_key(cfg), *m5.spectral_start(spec, ref))
        real, calls = m5.restart, []

        def first_round_fails(*args, **kw):
            check, phi2 = real(*args, **kw)
            calls.append(1)
            return ({**check, "ok": False} if len(calls) == 1 else check), phi2

        with mock.patch.object(m5, "restart", first_round_fails):
            phi2, r2 = m5.confirm(s, spec, m5.config_key(cfg), phi, r)
        self.assertEqual(len(r2["restart_rounds"]), 2, "one more round after the failed one")
        self.assertFalse(r2["restart_rounds"][0]["ok"])
        self.assertTrue(r2["restart"]["ok"])
        self.assertIs(r2["restart"], r2["restart_rounds"][-1])
        self.assertGreater(r2["passes"], r["passes"] + r2["restart_rounds"][0]["passes"], "the run-on fit's passes are counted")
        self.assertAlmostEqual(r2["f"], lowrank.objective(spec, lowrank.cpu_pass(m5.train_problem(s, spec)), phi2)[0],
                               delta=1e-9 * abs(r2["f"]))
        with mock.patch.object(m5, "restart", lambda *a, **k: ({**real(*a, **k)[0], "ok": False}, phi)):
            _, r3 = m5.confirm(s, spec, m5.config_key(cfg), phi, r)
        self.assertEqual(len(r3["restart_rounds"]), tune.RESTART_ROUNDS, "at most RESTART_ROUNDS checks")
        self.assertFalse(r3["restart"]["ok"])

    def test_a_failed_hard_check_stops_the_later_stages(self):
        data, _, _ = shared()
        ran = []

        def failing(cx):
            ran.append("equivalence")
            cx.hard.append(m5.check("planted failure", 1, 0))
            return {}

        def later(cx):
            ran.append("bench")
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            args = m5.argparse.Namespace(out=Path(tmp), smoke=True, stages="equivalence,bench", redo="", games=None,
                                         device="cpu", threads=1)
            with mock.patch.dict(m5.RUNNERS, {"equivalence": failing, "bench": later}), \
                    mock.patch.object(m5, "subset", lambda *a, **k: None), quiet():
                r = m5.run(args, data, reference_tau2(data), tune.Log(Path(tmp) / "log.txt"))
            written = {p.stem for p in (Path(tmp) / "m5_smoke" / "c2" / "stages").iterdir()}
        self.assertEqual(ran, ["equivalence"])
        self.assertEqual(r["skipped_stages"], ["bench"])
        self.assertEqual(written, {"equivalence"}, "a stage that did not run leaves no stage file")
        self.assertIn("**Stopped early.** bench", m5.render({**r, "stages": {}}))


class Isolation(unittest.TestCase):
    def test_outcomes_outside_the_training_subset_change_no_fitted_bit(self):
        """The half subset's cells are too thin for a tau2 above the floor, so its empirical-Bayes penalties
        would leave every table near 0; interaction penalties of 2**-8 times them keep the tables in play."""
        data, s, _ = shared()
        mask = np.zeros(len(data.train.y), bool)
        mask[::2] = True
        flipped = data._replace(train=data.train._replace(y=np.where(mask, data.train.y, 1 - data.train.y)),
                                validation=data.validation._replace(y=1 - data.validation.y))
        weak = {"S": 0, "L": -8, "X": -8, "A": -8}
        out = []
        for d in (data, flipped):
            sub = m5.subset(d, mask)
            theta, r = tune.fit(sub.base, "LR3", weak, tune.counting_start(sub.base, "LR3"), None, "counting")
            cfg = m5.Config("M51", k=2, eF=-8)
            spec = m5.spec_for(sub, cfg)
            phi, _ = m5.fit(sub, spec, m5.config_key(cfg), *m5.spectral_start(spec, m5.Reference(theta, "lr3", sub.games_sha)))
            out.append((sub, theta, phi, spec))
        self.assertEqual(out[0][0].games_sha, out[1][0].games_sha)
        L, _ = lowrank.decompose(out[0][3], out[0][2])
        self.assertGreater(np.abs(L).max(), 0.05, "the fitted tables are not trivially 0")
        np.testing.assert_array_equal(out[0][1], out[1][1], "LR3's fitted bits")
        np.testing.assert_array_equal(out[0][2], out[1][2], "M5.1's fitted bits")

        sub, theta, _, _ = out[0]
        other = m5.subset(data, ~mask)
        spec = m5.spec_for(sub, m5.Config("M51", k=2))
        start = m5.spectral_start(spec, m5.Reference(theta, "lr3", other.games_sha))
        with self.assertRaises(ValueError):
            m5.fit(sub, spec, "M51_k2_F+0_S+0", *start)

    def test_subset_recomputes_its_penalties_counts_and_seen(self):
        data, s, _ = shared()
        tr = data.train
        mask = (tr.champ[:, 0] != 0) & (tr.champ[:, 5] != 0)
        sub = m5.subset(s, mask)
        self.assertTrue(s.seen[0, 0] and not sub.seen[0, 0], "champion 0 is never a top laner in the subset")
        np.testing.assert_array_equal(sub.seen, sp.role_counts(sub.base.layout, sub.base.column_counts) > 0)
        counts = counting.count(*(a[mask] for a in tr), data.shape)
        np.testing.assert_array_equal(sub.base.counts.pair_n, counts.pair_n)
        lam = 1 / (16 * counting.tau2(counts, 50.0))
        np.testing.assert_allclose(sub.base.pen["group_lambda"], lam, rtol=1e-15)
        self.assertFalse(np.allclose(sub.base.pen["group_lambda"], s.base.pen["group_lambda"]), "lambda^EB is the subset's")
        np.testing.assert_array_equal(sub.mu_eb, lam)
        np.testing.assert_array_equal(sub.base.column_counts, logistic.column_counts(sub.base.layout, tr.champ[mask], tr.patch[mask]))
        self.assertEqual(sub.games_sha, m5.games_sha(data.rowid[mask]))
        self.assertNotEqual(sub.games_sha, s.games_sha)
        self.assertEqual(len(sub.base.data.validation.y), len(data.validation.y), "the validation fold is unchanged")


class ResidualEmpiricalBayes(unittest.TestCase):
    def counts(self, problem):
        n = len(problem.y)
        return counting.count(problem.champ, problem.patch, np.zeros(n, np.uint8), problem.y, (*problem.layout, 1))

    def test_zero_tables_give_the_pooled_tau2_and_the_planted_tables_explain_their_cells(self):
        """Planted tables are centred, as a fitted L is, because the counting strengths behind E already hold a
        table's main effects, and small (cells up to about 1.3 log-odds), where the one-step prediction L D / N holds."""
        data, s, _ = shared()
        counts = s.base.counts
        np.testing.assert_allclose(m5.residual_tau2(counts, np.zeros((25, 12, 12))), pooled.tau2(counts, 50.0), rtol=1e-12)
        rng = np.random.default_rng(3)
        every = np.ones(8, bool)
        T = centre2(np.outer(rng.normal(0, 0.4, 8), rng.normal(0, 0.4, 8)), every, every)
        A = np.outer(rng.normal(0, 0.4, 8), rng.normal(0, 0.4, 8))
        A = centre2(A - A.T, every, every)
        problem, _, _ = planted(Layout(1, 8), 12000, 4, {7: T, 0: A})
        counts = self.counts(problem)
        truth = np.zeros((25, 8, 8))
        truth[7], truth[0] = T, A
        flipped = truth.copy()
        flipped[7] = T.T
        none, right, wrong = (m5.residual_tau2(counts, L) for L in (np.zeros_like(truth), truth, flipped))
        for g in (0, 7):
            self.assertLess(right[g], 0.25 * none[g], f"group {g}: the planted table explains its cells")
        self.assertLess(right[7], wrong[7], "cells are read as (row in role a, column the enemy in role b)")

    def test_in_sample_residual_variance_is_below_the_cross_fitted(self):
        """§5.4: an L fitted on the same cells absorbs part of their noise and biases tau2_R down; an L from the
        other half carries its own error and biases it up. So tau2_in < tau2_cross."""
        rng = np.random.default_rng(5)
        T = np.outer(rng.normal(0, 0.4, 8), rng.normal(0, 0.4, 8))
        problem, _, _ = planted(Layout(1, 8), 16000, 6, {7: T})
        halves = []
        for part in (slice(0, 8000), slice(8000, None)):
            half = problem._replace(champ=problem.champ[part], patch=problem.patch[part], y=problem.y[part])
            counts = self.counts(half)
            R = pooled.table(counts, 50.0, pooled.tau2(counts, 50.0))
            seen = np.ones(8, bool)
            L = np.stack([truncation(centre2(R[g], seen, seen), 2 if lane(g) else 1) for g in range(25)])
            halves.append((counts, L))
        (ca, la), (cb, lb) = halves
        eb = m5.residual_eb(ca, cb, la, lb, la, lb)
        self.assertTrue(np.all(eb["tau2_in"] <= eb["tau2_cross"]), "in-sample at or below cross-fitted in every group")
        self.assertLess(eb["tau2_in"][7], eb["tau2_cross"][7])
        np.testing.assert_allclose(eb["mu_eb"], 1 / (16 * eb["tau2_cross"]), rtol=1e-15)
        np.testing.assert_allclose(eb["mu_in"], 1 / (16 * eb["tau2_in"]), rtol=1e-15)
        np.testing.assert_allclose(eb["share"], 1 - eb["tau2_cross"] / eb["tau2_pooled"], rtol=1e-15)
        self.assertGreater(eb["share"][7], 0.5, "the planted low-rank table holds most of its group's between-cell variance")


class Adam(unittest.TestCase):
    def test_minibatch_gradients_average_to_the_full_gradient(self):
        _, s, ref = shared()
        for cfg in (m5.Config("M51", k=2), m5.Config("M52", eT=-2), m5.Config("M52F", k=2)):
            spec = m5.spec_for(s, cfg)
            phi = m5.spectral_start(spec, ref)[0] + np.random.default_rng(7).normal(0, 0.01, lowrank.size(spec))
            problem = m5.train_problem(s, spec)
            n = len(problem.y)
            _, grad = lowrank.objective(spec, lowrank.cpu_pass(problem), phi)
            order = np.random.default_rng([0, 0]).permutation(n)
            batches = [order[i:i + 700] for i in range(0, n, 700)]
            self.assertNotEqual(len(batches[-1]), 700, "the last batch is partial")
            total = sum(len(b) / n * m5.batch_gradient(spec, problem, phi, b) for b in batches)
            self.assertLess(np.abs(total - grad / n).max() / np.abs(grad / n).max(), 1e-12, cfg.family)

    def test_a_batch_counts_as_b_over_n_passes(self):
        _, s, ref = shared()
        spec = m5.spec_for(s, m5.Config("M51", k=2))
        n = len(s.base.data.train.y)
        trace = m5.Trace(spec, lowrank.cpu_pass(m5.train_problem(s, spec)), n)
        phi0 = m5.spectral_start(spec, ref)[0]
        phi, _ = m5.adam(trace, s, spec, phi0, 1e-3, epochs=3, batch=1000, decay_epochs=1)
        run = trace.close(phi)
        self.assertAlmostEqual(run["passes"], 3.0, places=12)
        self.assertEqual(len(run["trace"]), 4, "a trace point at the start and after each epoch")
        self.assertLess(run["trace"][-1]["f"], run["trace"][0]["f"])


class EndToEnd(unittest.TestCase):
    """Every stage and the report through the command line, on a P0 arrays directory of 8,000 synthetic games
    (4,670 training games, so the smoke subsample of 3,000 is a strict subset)."""

    def test_smoke_run_of_every_stage_and_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "arrays", Path(tmp) / "out"
            selection_manifest, _, _ = p0_arrays(root, 8_000, seed=41)
            data = q14.load(root, selection_manifest)
            for name, fold in (("train", data.train), ("validation", data.validation)):
                self.assertTrue(np.isin(fold.y, (0.0, 1.0)).all(), f"{name}: no test-fold outcome was loaded")
            reference = reference_tau2(data)
            s = tune.setup(data, reference, 1)
            theta, r = tune.fit(s, "LR3", m5.SELECTED, tune.counting_start(s, "LR3"), None, "counting")
            tune.Store(out / "fits").put(r, theta)
            (out / "tuning.json").write_text(json.dumps({"finals": {"LR3": {"key": r["key"]}}, "train_games": len(data.train.y)}))
            (Path(tmp) / "selection.json").write_text(json.dumps(selection_manifest))
            (Path(tmp) / "benchmark.json").write_text(json.dumps({"primary": {"families": {q14.SP: {"tau2": reference.tolist()}}}}))
            argv = ["--smoke", "--root", str(root), "--out", str(out), "--threads", "1"]
            with mock.patch.object(q14, "SELECTION", Path(tmp) / "selection.json"), \
                    mock.patch.object(q14, "REFERENCE", Path(tmp) / "benchmark.json"), \
                    mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "1"}), quiet():
                with self.assertRaises(SystemExit) as done:
                    m5.main(argv)
                m5.main(["--report", "--smoke", "--out", str(out)])
            c2 = out / "m5_smoke" / "c2"
            record = json.loads((c2 / "m5.json").read_text(encoding="utf-8"))
            md = (c2 / "m5.md").read_text(encoding="utf-8")
            stages = {p.stem for p in (c2 / "stages").iterdir()}

        self.assertEqual(done.exception.code, 0)
        self.assertEqual([h["check"] for h in record["hard"] if not h["ok"]], [], "every hard check passes")
        names = " | ".join(h["check"] for h in record["hard"])
        for name in ("test-fold games among the rows read for blue_win", "selection mask SHA-256", "tau2 at m = 50",
                     "(F_HF - F_HC) / N", "H-F certificate", "H-C certificate", "H-C at tau above every singular value",
                     "full fit: not ended by the pass cap", "selected full-fold LR3 present", "peak private memory"):
            self.assertIn(name, names)
        self.assertEqual(stages, set(m5.STAGES))
        st = record["stages"]
        self.assertTrue(record["smoke"])
        self.assertEqual(st["equivalence"]["gpu"], "skipped: --device cpu")
        self.assertEqual(st["equivalence"]["games"], m5.SMOKE_GAMES)
        self.assertEqual(set(st["bench"]["models"]), {"M51", "M52"})
        self.assertEqual(set(st["bench"]["models"]["M51"]["runs"]),
                         {"lbfgs_spectral_cpu", "lbfgs_random1_cpu", "lbfgs_random2_cpu", "lbfgs_random3_cpu",
                          "adam_0.001", "adam_0.003", "adam_0.01"})
        self.assertEqual(set(st["bench"]["selection"]["times"]), {"lbfgs_cpu", "adam"})
        self.assertIn(st["bench"]["selection"]["winner"], {"lbfgs_cpu", "adam", None})
        self.assertEqual(set(st["full_fit"]["projection"]["hours"]), {"measured", "250", "600", "1700"})
        self.assertIn("validation_change", st["full_fit"]["fit"]["restart"], "the smoke run records the restart check")
        self.assertGreaterEqual(st["full_fit"]["fit"]["restart_rounds"], 1)
        self.assertEqual((st["full_fit"]["device"], st["full_fit"]["cpu_rescore"]), ("cpu", None))
        self.assertEqual(record["skipped_stages"], [])
        starts = st["bench"]["models"]["M51"]["starts"]
        self.assertEqual(set(starts), {"lbfgs_random1_cpu", "lbfgs_random2_cpu", "lbfgs_random3_cpu"})
        for value in starts.values():
            self.assertEqual(set(value), {"f_gap_per_game", "validation_difference", "table_max_difference"})
        self.assertEqual(st["bench"]["models"]["M52"]["starts"], {}, "H-C is convex and has no random starts")
        self.assertNotIn("full fit: restart check", names, "and, as svd.py's smoke run, makes it no hard check")
        for path in m5.FILES:
            self.assertIn(path, record["run"]["code"]["files"])
        self.assertIn("**Smoke run.**", md)
        self.assertIn("## Hard checks", md)
        self.assertNotIn("**NO**", md)
        self.assertIn("**Winner:", md)


if __name__ == "__main__":
    unittest.main()
