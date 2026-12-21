"""Checkpoint D's procedures (scripts/q1_4/m5_d.py, m5_eval.py, m5_m53.py): the tuner's edge rule, margins, refinements and
parsimony on a stub whose validation losses are written down; D-111's exact one-step prediction against the linear one on
planted worlds (the re-test D-111 asks for before the exact prediction may replace the linear one); half-step
configuration keys; D-123's early-stop probe; and every D stage end to end on synthetic P0 arrays, including a replay in a
new invocation that computes no fit. Expected values come from the brief's rules (docs/research/Q1.4_M5.md §3.6, §4.8, §5.4,
§7.3; D-064, D-069, D-111, D-123), written out here."""
from __future__ import annotations

import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_d, pooled, tune
from src import lowrank
from src.logistic import Layout
from tests.test_logistic import p0_arrays
from tests.test_lowrank import centre2, planted
from tests.test_m5 import counting_passes, reference_tau2


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class Stub(m5_d.Study):
    """A study whose validation losses come from early(cfg) and, once a configuration is tightened, from tight(cfg)."""

    def __init__(self, early, tight=None):
        self.early_fn, self.tight_fn = early, tight or early
        self.tightened, self.fitted = [], []
        self.steps, self.flags, self.done, self._cache, self._families = [], [], {}, {}, {}
        self.cx = types.SimpleNamespace(log=lambda *_: None)
        self.sc = types.SimpleNamespace(name="stub", scale="full")

    def ensure(self, fam, cfg, beyond_grid=False):
        if cfg not in self.fitted:
            self.fitted.append(cfg)
        self.note(fam, cfg)
        return None, {"key": m5.config_key(cfg)}

    def tight(self, fam, cfg, beyond_grid=False):
        if cfg not in self.tightened:
            self.tightened.append(cfg)
        self.note(fam, cfg)
        return None, {"key": m5.config_key(cfg)}

    def is_tight(self, fam, cfg):
        return cfg in self.tightened

    def value(self, fam, cfg):
        return self.tight_fn(cfg) if cfg in self.tightened else self.early_fn(cfg)


FAM = m5_d.Family("M51", "spectral", None, 1e-9, 0.0)


class Tuner(unittest.TestCase):
    def test_edge_rule_extends_past_a_winning_edge_until_the_best_is_interior(self):
        st = Stub(lambda c: 0.6 + 1e-4 * (c.eF + 3.5) ** 2)
        best = st.grid(FAM, m5.Config("M51", k=8), "eF", (1, 3, 5), 2, "kappa_F")
        self.assertEqual(best.eF, -3)
        self.assertEqual([c.eF for c in st.fitted], [1, 3, 5, -1, -3, -5])
        self.assertEqual(st.flags, [])

    def test_edge_rule_stops_after_three_extensions_with_a_flag(self):
        st = Stub(lambda c: 0.6 + 1e-4 * c.eF)
        best = st.grid(FAM, m5.Config("M51", k=8), "eF", (1, 3, 5), 2, "kappa_F")
        self.assertEqual([c.eF for c in st.fitted], [1, 3, 5, -1, -3, -5])
        self.assertEqual(best.eF, -5)
        self.assertEqual(len(st.flags), 1, "still at the edge after the third extension")

    def test_edge_rule_stays_inside_the_exponent_range(self):
        st = Stub(lambda c: 0.6 + 1e-4 * c.eF)
        best = st.grid(FAM, m5.Config("M51", k=8), "eF", (-7, -5), 2, "kappa_F")
        self.assertEqual([c.eF for c in st.fitted], [-7, -5])
        self.assertEqual(best.eF, -7, "-9 would leave EXPONENT_RANGE")

    def test_decide_takes_near_ties_on_tight_fits(self):
        a, b, c = (m5.Config("M51", k=k) for k in (1, 2, 4))
        early = {a: 0.6000000, b: 0.6000004, c: 0.6000100}
        tight = {a: 0.6000003, b: 0.6000001, c: 0.6000100}
        st = Stub(early.get, tight.get)
        self.assertEqual(st.decide(FAM, [a, b, c], "k"), b, "the tight fits reverse the early order")
        self.assertEqual(sorted(st.tightened), sorted([a, b]), "c was 1e-5 away, outside the 1e-6 margin")

    def test_margin_is_ten_times_the_probe_error_with_a_floor(self):
        st = Stub(lambda c: 0.6)
        self.assertEqual(st.margin(FAM._replace(error=1e-9)), 1e-6)
        self.assertAlmostEqual(st.margin(FAM._replace(error=3e-7)), 3e-6, places=18)

    def test_adopt_needs_the_threshold_and_tightens_near_it(self):
        base, cand = m5.Config("M51", k=8), m5.Config("M51", k=8, eF=1)
        for gain, adopted, tightened in ((2e-5, True, False), (5e-6, False, False), (1.05e-5, True, True), (0.95e-5, False, True)):
            st = Stub({base: 0.6, cand: 0.6 - gain}.get)
            self.assertEqual(st.adopt(FAM, base, cand, "x"), adopted, gain)
            self.assertEqual(bool(st.tightened), tightened, gain)

    def test_parsimony_picks_the_smallest_k_within_1e_5_of_the_best(self):
        vals = {1: 0.60010, 2: 0.6000080, 4: 0.6000020, 8: 0.6000000, 16: 0.6000001, 32: 0.6000003}
        st = Stub(lambda c: vals[c.k])
        for k in vals:
            st.note(FAM, m5.Config("M51", k=k))
        self.assertEqual(st.parsimony(FAM, m5.Config("M51", k=8)).k, 2)
        self.assertEqual(st.tightened, [], "8e-6 is 2e-6 from the threshold, outside the 1e-6 margin")

    def test_parsimony_uses_each_k_s_best_configuration_and_tightens_near_the_threshold(self):
        vals = {(2, 3): 0.6000096, (2, 1): 0.6000200, (8, 3): 0.6000000}
        st = Stub(lambda c: vals[(c.k, c.eF)], lambda c: vals[(c.k, c.eF)] + (1e-6 if c.k == 2 else 0.0))
        for k, e in vals:
            st.note(FAM, m5.Config("M51", k=k, eF=e))
        chosen = st.parsimony(FAM, m5.Config("M51", k=8, eF=3))
        self.assertIn(m5.Config("M51", k=2, eF=3), st.tightened, "9.6e-6 is within the margin of the threshold")
        self.assertEqual(chosen, m5.Config("M51", k=8, eF=3), "tight, k = 2 is 1.06e-5 away and loses")

    def test_hc_path_extends_tau_down_then_takes_an_adopted_half_step(self):
        def val(c):
            return 0.6 + 1e-4 * (c.eT + 5.4) ** 2 + 1e-5 * abs(c.eR)
        st = Stub(val)
        fam = m5_d.Family("M52", "path", None, 1e-9, 0.0)
        st._families["M52"] = fam
        st.hc_family = lambda: fam
        best = st.hc_select()
        tried = {(c.eR, c.eT) for c in st.fitted}
        self.assertTrue({(e, t) for e in (0, -1, 1) for t in (-1, -2, -3, -4)} <= tried, "the full grid")
        self.assertIn((0, -5), tried, "edge rule below the grid at the best kappa_R")
        self.assertIn((0, -6), tried, "-5 is still the edge, so one more")
        self.assertEqual((best.eR, best.eT), (0, -5.5), "half step toward -6 gains 1.5e-5 over -5")
        self.assertEqual(m5.config_key(best), "M52_R+0_T-5.5_S+0")
        self.assertFalse(any("kappa_R" in f for f in st.flags), "kappa_R = 1 is inside its grid")


class Configurations(unittest.TestCase):
    def test_half_steps_and_extensions_need_beyond_grid_and_round_trip(self):
        for e in (-5, 0, -2.5, 1.5):
            cfg = m5.Config("M52", eT=e)
            self.assertEqual(m5.check_config(cfg, "full", beyond_grid=True), cfg)
            self.assertEqual(m5.parse_key(m5.config_key(cfg)), cfg)
            with self.assertRaises(ValueError):
                m5.check_config(cfg, "full")
        self.assertEqual(m5.config_key(m5.Config("M52", eT=-2.5)), "M52_R+0_T-2.5_S+0")
        for bad in (m5.Config("M52", eT=-2.25), m5.Config("M51", k=8, eF=1.5), m5.Config("M52", eT=-9)):
            with self.subTest(cfg=bad), self.assertRaises(ValueError):
                m5.check_config(bad, "full", beyond_grid=True)


class Probe(unittest.TestCase):
    def test_verdict_against_d064_limits(self):
        n, rec = 1000, {"f": 500.0, "validation": 0.6, "passes": 100.0}
        self.assertTrue(m5.probe_verdict(1e-9, None, rec, n)["passed"], "a rule that never triggered stops at the tight end")
        ok = m5.probe_verdict(1e-9, {"iteration": 40, "passes": 41.0, "f": 500.0 + 0.9e-8 * n, "validation": 0.6 + 0.9e-7}, rec, n)
        self.assertTrue(ok["passed"])
        self.assertAlmostEqual(ok["fraction_of_passes"], 0.41)
        f_bad = m5.probe_verdict(1e-9, {"iteration": 40, "passes": 41.0, "f": 500.0 + 1.1e-8 * n, "validation": 0.6}, rec, n)
        v_bad = m5.probe_verdict(1e-9, {"iteration": 40, "passes": 41.0, "f": 500.0, "validation": 0.6 - 1.1e-7}, rec, n)
        self.assertFalse(f_bad["passed"])
        self.assertFalse(v_bad["passed"])

    def test_a_probed_fit_records_where_the_rule_would_have_stopped(self):
        from tests.test_m5 import shared
        _, s, ref = shared()
        spec = m5.spec_for(s, m5.Config("M51", k=4))
        start = m5.spectral_start(spec, ref)
        phi, r = m5.fit(s, spec, "M51_k4", *start, probe=1e-6)
        p = r["early_stop_probe"]
        self.assertTrue(p["triggered"])
        self.assertLess(p["iteration"], r["iterations"])
        self.assertGreaterEqual(p["f_gap_per_game"], 0.0)
        self.assertEqual(p["passed"], p["f_gap_per_game"] <= tune.TARGET_GAP and p["validation_gap"] <= tune.TARGET_VALIDATION)
        _, plain = m5.fit(s, spec, "M51_k4", *start)
        self.assertEqual(plain["f"], r["f"], "the probe does not change the fit")
        with self.assertRaises(ValueError):
            m5.fit(s, spec, "M51_k4", *start, rule=1e-9, probe=1e-9)


def planted_counts(cells_scale: float, seed: int):
    """Two halves of a planted world with a rank-1 cross-role table (group 7) and a lane table (group 0), each centred, at
    a given cell scale in log-odds, and the truth."""
    rng = np.random.default_rng(seed)
    every = np.ones(8, bool)
    T = centre2(np.outer(rng.normal(0, 1, 8), rng.normal(0, 1, 8)), every, every)
    T *= cells_scale / np.abs(T).max()
    A = np.outer(rng.normal(0, 1, 8), rng.normal(0, 1, 8))
    A = centre2(A - A.T, every, every)
    A *= cells_scale / np.abs(A).max()
    truth = np.zeros((25, 8, 8))
    truth[7], truth[0] = T, A
    problem, _, _ = planted(Layout(1, 8), 40000, seed, {7: T, 0: A})
    halves = []
    for part in (slice(0, 20000), slice(20000, None)):
        n = len(problem.y[part])
        halves.append(counting.count(problem.champ[part], problem.patch[part], np.zeros(n, np.uint8), problem.y[part], (1, 8, 1)))
    return halves, truth


class ResidualPrediction(unittest.TestCase):
    """D-111: the exact one-step prediction sum_p n_p sigmoid(logit e_p + L) against the linear E + L D."""

    def test_exact_prediction_agrees_with_the_linear_one_to_first_order(self):
        (counts, _), truth = planted_counts(0.5, 3)
        N, W, E, D = pooled._sums(counts, 50.0)
        for t in (1e-2, 1e-3):
            gap = m5.exact_prediction(counts, t * truth) - (E + t * truth * D)
            ok = N > 0
            self.assertLess(np.abs(gap[ok]).max(), 0.3 * t * t * np.abs(truth[ok] ** 2 * N[ok]).max() + 1e-9,
                            "the difference is second order in L")
        np.testing.assert_allclose(m5.exact_prediction(counts, np.zeros_like(truth)), E, rtol=1e-12, atol=1e-9)

    def test_on_small_cells_both_predictions_explain_the_planted_tables(self):
        (ca, cb), truth = planted_counts(0.6, 5)
        for exact in (False, True):
            none = m5.residual_tau2(ca, np.zeros_like(truth), exact=exact)
            right = m5.residual_tau2(ca, truth, exact=exact)
            for g in (0, 7):
                self.assertLess(right[g], 0.25 * none[g], f"group {g}, exact {exact}")

    def test_on_large_cells_the_exact_prediction_explains_more(self):
        (ca, _), truth = planted_counts(3.0, 7)
        lin = m5.residual_tau2(ca, truth)
        ex = m5.residual_tau2(ca, truth, exact=True)
        none = m5.residual_tau2(ca, np.zeros_like(truth))
        for g in (0, 7):
            self.assertLess(ex[g], lin[g], f"group {g}: linearization error is left in the linear residual variance")
            self.assertLess(ex[g], 0.25 * none[g], f"group {g}: the exact prediction explains the planted cells")

    def test_the_5_percent_rule_keeps_linear_on_small_cells_and_switches_on_large(self):
        for scale, rule in ((0.15, "linear"), (3.0, "exact")):
            (ca, cb), truth = planted_counts(scale, 11)
            halves = {"A": (types.SimpleNamespace(s=types.SimpleNamespace(base=types.SimpleNamespace(counts=ca))), truth),
                      "B": (types.SimpleNamespace(s=types.SimpleNamespace(base=types.SimpleNamespace(counts=cb))), truth)}
            out = m5_d.residual_diagnostic(types.SimpleNamespace(log=lambda *_: None), halves)
            self.assertEqual(out["rule"], rule, scale)
            expected = out["linear"]["mu_eb"] if rule == "linear" else out["exact"]["mu_eb"]
            np.testing.assert_allclose(out["mu_eb"], expected)
            self.assertEqual(out["max_mu_change"] < m5_d.MU_RULE, rule == "linear")
            self.assertIn(out["hm7"]["verdict"], ("supported", "refuted", "unresolved"))


class EndToEnd(unittest.TestCase):
    """Every D stage through m5.main on a P0 arrays directory of 8,000 synthetic games: the pilot (1,500 games), the full
    scope's training stages (3,000 games, the smoke cap), then the evaluation and M5.3 in a new invocation that must compute
    no fit, and a rerun of the training stages that computes none either."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.root = tmp / "arrays"
        sel, _, _ = p0_arrays(cls.root, 8_000, seed=41)
        data = q14.load(cls.root, sel)
        (tmp / "selection.json").write_text(json.dumps(sel))
        (tmp / "benchmark.json").write_text(json.dumps({"primary": {"families": {q14.SP: {"tau2": reference_tau2(data).tolist()}}}}))
        cls.patches = (mock.patch.object(q14, "SELECTION", tmp / "selection.json"),
                       mock.patch.object(q14, "REFERENCE", tmp / "benchmark.json"),
                       mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "1"}))
        cls.out = tmp / "out"
        cls.lbfgs_calls = {}
        cls.codes = {}
        sizes, passes = counting_passes()
        with passes, mock.patch.object(m5, "full_fold_lr3", side_effect=AssertionError("a smoke run read the full-fold LR3")):
            cls.codes["pilot"] = cls.main("pilot", name="pilot")
            cls.codes["train"] = cls.main("m51_sweep,m51_select,m51_seeds,halves_m51,residual_diagnostic,hc_path,hf,halves_hybrid",
                                          name="train")
        cls.sizes = sizes
        cls.codes["replay"] = cls.main("evaluate,m53", name="replay", count="replay")
        cls.codes["rerun"] = cls.main("m51_sweep,m51_select,hc_path", name="rerun", count="rerun")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def main(cls, stages, name, count=None):
        real, calls = q14.lbfgs, []

        def counted(*a, **k):
            calls.append(1)
            return real(*a, **k)
        with contextlib.ExitStack() as stack:
            for p in cls.patches:
                stack.enter_context(p)
            stack.enter_context(quiet())
            if count:
                stack.enter_context(mock.patch.object(q14, "lbfgs", counted))
            try:
                m5.main(["--smoke", "--stages", stages, "--root", str(cls.root), "--out", str(cls.out), "--threads", "1",
                         "--name", name, "--device", "cpu"])
            except SystemExit as e:
                code = e.code
        if count:
            cls.lbfgs_calls[count] = len(calls)
        return code

    def record(self, name):
        return json.loads((self.out / "m5_smoke" / "d" / f"{name}.json").read_text(encoding="utf-8"))

    def test_every_invocation_completes_with_every_hard_check_passing(self):
        self.assertEqual(self.codes, {"pilot": 0, "train": 0, "replay": 0, "rerun": 0})
        for name in ("pilot", "train", "replay", "rerun"):
            r = self.record(name)
            self.assertEqual([h["check"] for h in r["hard"] if not h["ok"]], [], name)
            self.assertEqual((r["device_requested"], r["device_actual"], r["cpu_fallback"]), ("cpu", "cpu", False))

    def test_no_smoke_pass_sees_more_than_the_smoke_cap(self):
        self.assertTrue(self.sizes)
        self.assertLessEqual(max(self.sizes), m5.SMOKE_GAMES)

    def test_the_replay_and_the_rerun_compute_no_fit(self):
        self.assertEqual(self.lbfgs_calls, {"replay": 0, "rerun": 0})
        a, b = self.record("train")["stages"], self.record("rerun")["stages"]
        self.assertEqual(a["m51_select"]["selected"], b["m51_select"]["selected"])
        self.assertEqual(a["hc_path"]["selected"], b["hc_path"]["selected"])

    def test_the_pilot_uses_only_its_own_games(self):
        p = self.record("pilot")["stages"]["pilot"]
        self.assertEqual(p["games"], m5.SMOKE_GAMES // 2)
        self.assertEqual(set(p["lr3"]) >= {"exps", "steps", "configurations"}, True, "LR3 was tuned on the pilot's games")
        for stage in ("m51_seeds", "hc_path", "hf"):
            self.assertTrue(all(c["ok"] for c in p[stage]["verify"]["checks"]), stage)
        e = p["evaluate"]
        self.assertEqual(e["scope"], "pilot")
        self.assertIn("H1.3 (500k part)", e["readouts"])
        for k in ("M5.1 - LR3", "M5.2 - LR3", "M5.2F - M5.1"):
            self.assertIn(k, e["paired"])

    def test_records_carry_what_the_report_needs(self):
        st = self.record("train")["stages"]
        self.assertEqual([c["k"] for c in st["m51_sweep"]["curve"]], list(m5.KS))
        self.assertTrue(st["m51_sweep"]["probe"]["config"].startswith("M51_k8_F+3"))
        sd = st["m51_seeds"]
        self.assertEqual(set(sd["runs"]), {"spectral", "random1", "random2", "random3"})
        self.assertIn(sd["hm6"]["verdict"], ("supported", "refuted", "unresolved"))
        self.assertIn(st["residual_diagnostic"]["rule"], ("linear", "exact"))
        self.assertIn("limit", st["hc_path"])
        self.assertTrue(all(c["ok"] for c in st["hf"]["nesting"]["checks"]))
        ev = self.record("replay")["stages"]["evaluate"]
        for model in ("baseline", "LR3", "M5.1", "M5.2", "M5.2F", "M5.2 (R = 0)", "M5.2F (L = 0)", "M5.1 (calibrated)"):
            self.assertIn(model, ev["models"])
        for name in ("HM4", "HM5", "HM6", "HM7"):
            self.assertIn(name, ev["forecasts"])
        m53 = self.record("replay")["stages"]["m53"]
        self.assertEqual(set(m53["by_min_games"]), {"1000", "10000"})
        self.assertEqual(len(m53["groups"]), 25)


if __name__ == "__main__":
    unittest.main()


REPO = Path(__file__).resolve().parents[1]


class PlanFiles(unittest.TestCase):
    """The finalized checkpoint D plan: protected until D2's approval, explicit hardware, complete fingerprints."""

    def setUp(self):
        from scripts.q1_4 import m5_guard
        self.guard = m5_guard
        self.d = m5_guard.load_plan(REPO / "scripts/q1_4/plans/d.json")
        self.pilot = m5_guard.load_plan(REPO / "scripts/q1_4/plans/d_pilot.json")

    def test_the_plan_is_a_draft_and_the_runner_refuses_it(self):
        from scripts.q1_4 import m5_queue
        self.assertTrue(self.d["draft"])
        self.assertNotIn("draft", self.pilot, "the pilot plan was approved on 2026-12-20 (D-133)")
        with quiet():
            self.assertEqual(m5_queue.run(REPO / "scripts/q1_4/plans/d.json"), 2)

    def test_every_experiment_names_its_device_and_training_runs_on_the_gpu(self):
        for e in self.d["experiments"]:
            args = e["args"]
            self.assertIn("--device", args, e["id"])
            self.assertNotIn("--allow-cpu-fallback", args, e["id"])
            device = args[args.index("--device") + 1]
            stages = args[args.index("--stages") + 1].split(",")
            expected = "cpu" if set(stages) <= {"evaluate", "m53"} else "cuda"
            self.assertEqual(device, expected, e["id"])

    def test_the_plan_covers_every_d_stage_and_the_code_and_data_they_read(self):
        stages = [s for e in self.d["experiments"][1:] for s in e["args"][e["args"].index("--stages") + 1].split(",")]
        self.assertEqual(sorted(stages), sorted(m5_d.D_STAGES))
        self.assertTrue(set(m5.FILES) | set(m5_d.FILES) <= set(self.d["code"]))
        for f in ("data/arrays/manifest.json", "outputs/q1_2/selection.json", "outputs/q1_3/splits.json", "outputs/q1_4/tuning.json",
                  "outputs/q1_4/m5/artifacts/weighted_blocks.npz"):
            self.assertIn(f, self.d["data"])
        self.assertTrue(all((REPO / f).exists() for f in self.d["code"]), "every code file exists")

    def test_the_pilot_plan_repeats_d_s_first_entries_and_shares_their_fingerprints(self):
        self.assertEqual(self.pilot["experiments"], self.d["experiments"][:2])
        self.assertEqual((self.pilot["ledger"], self.pilot["code"], self.pilot["data"]), (self.d["ledger"], self.d["code"], self.d["data"]))
        fd, fp = self.guard.plan_fingerprints(self.d), self.guard.plan_fingerprints(self.pilot)
        self.assertEqual(fp["d1_pilot_500k"], fd["d1_pilot_500k"])
        self.assertEqual(self.guard.requires(self.d, "d2_m51_sweep"), ["d0_smoke", "d1_pilot_500k"], "full scale waits for the pilot")
        self.assertEqual(self.guard.requires(self.d, "d11_m53")[-1], "d9_halves_hybrid", "M5.3 is independent of the evaluation only")


class Plans(unittest.TestCase):
    """D stages under a plan through m5.main: explicit devices, complete code lists, gates and pause and resume."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.root = tmp / "arrays"
        sel, _, _ = p0_arrays(cls.root, 8_000, seed=43)
        data = q14.load(cls.root, sel)
        (tmp / "selection.json").write_text(json.dumps(sel))
        (tmp / "benchmark.json").write_text(json.dumps({"primary": {"families": {q14.SP: {"tau2": reference_tau2(data).tolist()}}}}))
        cls.patches = (mock.patch.object(q14, "SELECTION", tmp / "selection.json"),
                       mock.patch.object(q14, "REFERENCE", tmp / "benchmark.json"),
                       mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "1"}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, name, stages="m51_sweep", device="cpu", extra=()):
        out = Path(self.tmp.name) / f"out_{name}"
        return ["--smoke", "--stages", stages, "--root", str(self.root), "--out", str(out), "--threads", "1", "--name", name,
                *(["--device", device] if device else []), *extra]

    def plan(self, name, experiments, code=None):
        tmp = Path(self.tmp.name)
        path = tmp / f"{name}.json"
        path.write_text(json.dumps({"name": name, "ledger": str(tmp / "ledger" / name),
                                    "code": list(m5.FILES) + list(m5_d.FILES) if code is None else code,
                                    "data": [str(self.root / "manifest.json"), str(tmp / "selection.json"), "outputs/q1_3/splits.json"],
                                    "experiments": [{"id": i, "module": "scripts.q1_4.m5", "args": a} for i, a in experiments]}),
                        encoding="utf-8")
        return path

    def main(self, args, plan=None, exp=None):
        with contextlib.ExitStack() as stack:
            for p in self.patches:
                stack.enter_context(p)
            stack.enter_context(quiet())
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            try:
                m5.main(args + (["--plan", str(plan), "--experiment", exp] if plan else []))
            except SystemExit as e:
                return e.code

    def test_a_plan_entry_must_name_its_device_and_a_gpu_entry_may_not_fall_back(self):
        a = self.args("nodev", device=None)
        self.assertEqual(self.main(a, self.plan("nodev", [("x", a)]), "x"), 2)
        b = self.args("fallback", device="cuda", extra=("--allow-cpu-fallback",))
        self.assertEqual(self.main(b, self.plan("fallback", [("x", b)]), "x"), 2)

    def test_a_plan_must_list_every_file_that_computes_d_results(self):
        a = self.args("code")
        self.assertEqual(self.main(a, self.plan("code", [("x", a)], code=list(m5.FILES)), "x"), 2, "m5_d's files are missing")

    def test_cuda_requested_but_unavailable_stops_before_reading_data(self):
        a = self.args("cuda", device="cuda")
        with mock.patch.object(m5.m5_torch, "available", return_value=False), \
                mock.patch.object(q14, "load", side_effect=AssertionError("data read")):
            self.assertNotEqual(self.main(a), 0)

    def test_a_paused_d_fit_checkpoints_exits_4_and_resumes_to_a_completed_experiment(self):
        a = self.args("pause")
        plan = self.plan("pause", [("sweep", a)])
        calls = {"n": 0}
        real = m5.m5_guard.Watchdog.violation

        def violation(dog, force=False):
            calls["n"] += 1
            return "pause requested (test)" if calls["n"] == 30 else real(dog, force)

        with mock.patch.object(m5.m5_guard.Watchdog, "violation", violation):
            self.assertEqual(self.main(a, plan, "sweep"), m5.m5_guard.EXIT_INTERRUPTED)
        ledger = m5.m5_guard.Ledger(Path(self.tmp.name) / "ledger" / "pause")
        self.assertEqual(ledger.get("sweep")["state"], "interrupted")
        fits = Path(self.tmp.name) / "out_pause" / "m5_smoke" / "d" / "fits" / "full"
        self.assertEqual(len(list(fits.glob("*.partial.json"))), 1, "the interrupted fit left its checkpoint")
        self.assertEqual(self.main(a, plan, "sweep"), 0)
        rec = ledger.get("sweep")
        self.assertEqual(rec["state"], "completed")
        self.assertEqual(rec["device_actual"], "cpu")
        self.assertEqual(list(fits.glob("*.partial.*")), [])
        r = json.loads((Path(self.tmp.name) / "out_pause" / "m5_smoke" / "d" / "pause.json").read_text(encoding="utf-8"))
        self.assertTrue(any(f.get("resumed") for f in r["stages"]["m51_sweep"]["fits"]), "one sweep fit resumed from its checkpoint")
        self.assertEqual([h["check"] for h in r["hard"] if not h["ok"]], [])
        self.assertEqual(self.main(a, plan, "sweep"), 0, "completed and current: not repeated")

    def test_a_d_run_started_with_python_m_stops_at_the_pause_file(self):
        a = self.args("module")
        plan = self.plan("module", [("x", a)])
        with contextlib.ExitStack() as stack:
            for p in self.patches:
                stack.enter_context(p)
            stack.enter_context(quiet())
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(mock.patch.object(sys, "argv", ["m5", *a, "--plan", str(plan), "--experiment", "x"]))
            stack.enter_context(mock.patch.object(m5.m5_guard.Watchdog, "violation", lambda dog, force=False: "pause requested (test)"))
            stack.enter_context(warnings.catch_warnings())
            warnings.simplefilter("ignore", RuntimeWarning)
            with self.assertRaises(SystemExit) as e:
                runpy.run_module("scripts.q1_4.m5", run_name="__main__")
        self.assertEqual(e.exception.code, m5.m5_guard.EXIT_INTERRUPTED, "the D stage's fits poll the watchdog that main() set")

    def test_a_replayed_fit_that_is_missing_stops_the_stage_instead_of_being_refitted(self):
        a, b = self.args("lost_a"), self.args("lost_b", stages="m51_select")
        b[b.index("--out") + 1] = a[a.index("--out") + 1]
        plan = self.plan("lost", [("sweep", a), ("select", b)])
        self.assertEqual(self.main(a, plan, "sweep"), 0)
        fits = Path(a[a.index("--out") + 1]) / "m5_smoke" / "d" / "fits" / "full"
        lost = next(fits.glob("M51_k2_*_spectral_*.json"))
        lost.unlink()
        real, calls = q14.lbfgs, []

        def counted(*args, **kw):
            calls.append(1)
            return real(*args, **kw)
        with mock.patch.object(q14, "lbfgs", counted):
            self.assertEqual(self.main(b, plan, "select"), m5.m5_guard.EXIT_CRASHED, "the sweep's fit is gone: an error, not a refit")
        self.assertEqual(calls, [], "nothing was refitted")
        rec = m5.m5_guard.Ledger(Path(self.tmp.name) / "ledger" / "lost").get("select")
        self.assertEqual(rec["state"], "crashed")
        self.assertIn("Missing", rec["reason"])

    def test_a_d_experiment_waits_for_its_prerequisite_and_reruns_when_it_changes(self):
        a, b = self.args("gate_a"), self.args("gate_b", stages="m51_select")
        b[b.index("--out") + 1] = a[a.index("--out") + 1]
        plan = self.plan("gate", [("sweep", a), ("select", b)])
        self.assertEqual(self.main(b, plan, "select"), m5.m5_guard.EXIT_BLOCKED, "the sweep has not run")
        self.assertEqual(self.main(a, plan, "sweep"), 0)
        self.assertEqual(self.main(b, plan, "select"), 0)
        a2 = [*a[:a.index("--threads") + 1], "2", *a[a.index("--threads") + 2:]]
        plan2 = self.plan("gate", [("sweep", a2), ("select", b)])
        self.assertEqual(self.main(b, plan2, "select"), m5.m5_guard.EXIT_BLOCKED, "its prerequisite's configuration changed")
