"""Checkpoint B, the tuning protocol and the validation evaluation of stage 1.4 (scripts/q1_4/tune.py,
scripts/q1_4/evaluate.py and their renderers in scripts/q1_4/report.py), on synthetic drafts.

One synthetic run is shared by most classes: a small P0 arrays directory (tests/test_logistic.p0_arrays),
checkpoint B, the whole tuning protocol, the evaluation and the coefficient analysis, in a temporary
directory. Expected values come from the brief (docs/research/Q1.4.md §5.2 to §5.4) and are recomputed
here from the saved coefficients, the traces and the frozen counting model, never read back from the
output under test. The protocol's rules are also checked on hand-built fit stores with computing off,
where the next fit the protocol asks for names itself in tune.Missing."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_4 import evaluate, report, tune
from scripts.q1_4 import logistic as q14
from src import logistic
from src.logistic import GROUPS, MODELS, Layout, Problem
from tests.test_logistic import p0_arrays

LR = ("LR1", "LR2", "LR2E", "LR3", "LR3shared")
EB = {"S": 0, "L": 0, "X": 0, "A": 0}
PRIORS = (5.0, 20.0, 50.0)
_RUN = {}


SHARED_PEAK = "peak private memory under"


def failed(hard: list[dict]) -> list[str]:
    """The failed hard checks of a synthetic run, without the memory check. That check reads the peak of the whole test
    process, which earlier test modules raise (in the full suite tests/test_q1_3_reports takes it to 1,501 MB on its own),
    so it measures test order, not these 24,000 synthetic games. Real runs keep it."""
    return [h["check"] for h in hard if not h["ok"] and not h["check"].startswith(SHARED_PEAK)]


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def blocks(model):
    return MODELS["LR3" if model == "LR3shared" else model]


def log_loss(z, y):
    return np.logaddexp(0.0, z) - y * z


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def validation_logits(s, model, theta):
    va = s.data.validation
    return logistic.logits(s.layout, blocks(model), theta, va.champ, va.patch, s.counts.alpha[va.platform])


def validation_loss(s, model, theta):
    return float(log_loss(validation_logits(s, model, theta), s.data.validation.y).mean())


def eb_penalty(s, exps):
    """kappa = 2**e times the empirical-Bayes lambda of each column's class, written out table by table."""
    P, K = s.layout
    strength = P * 5 * K
    lam = np.empty(strength + len(GROUPS) * K * K)
    lam[:strength] = 2.0 ** exps["S"] * s.pen["strength_lambda"]
    for g, (a, b, enemy) in enumerate(GROUPS):
        e = exps.get("L" if a == b else "X" if enemy else "A", 0)
        lam[strength + g * K * K:strength + (g + 1) * K * K] = 2.0 ** e * s.pen["group_lambda"][g]
    return lam


def train_problem(s, model, exps):
    tr = s.data.train
    return Problem(s.layout, blocks(model), tr.champ, tr.patch, s.counts.alpha[tr.platform], tr.y, eb_penalty(s, exps))


def mtimes(root):
    return {p.name: p.stat().st_mtime_ns for p in root.iterdir()}


def decisions(tuning):
    return [(st["model"], st["step"], st.get("candidates"), st.get("chosen"), st.get("candidate"), st.get("adopted"))
            for st in tuning["steps"]]


def synthetic_run():
    """The shared run, built on first use and removed by tearDownModule."""
    if not _RUN:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        base = Path(tmp.name)
        selection_manifest, _, _ = p0_arrays(base / "arrays", 24_000, seed=41)
        data = q14.load(base / "arrays", selection_manifest)
        reference = counting.tau2(counting.count(*data.train, data.shape), 50.0)
        s = tune.setup(data, reference, 2)
        store = tune.Store(base / "fits")
        log = tune.Log(base / "logs" / "run.log")
        with quiet():
            full = tune.full_run(s, store, log)
            tuning = tune.tune(s, store, log, full)
            cz, cmodels = evaluate.counting_logits(s, PRIORS)
            validation = evaluate.evaluate(s, store, tuning, full, cz, cmodels)
            coefficients = evaluate.coefficients(s, store, tuning, full, cmodels, [f"c{k}" for k in range(12)])
        _RUN.update(tmp=tmp, base=base, s=s, store=store, full=full, tuning=tuning, cz=cz, cmodels=cmodels,
                    validation=validation, coefficients=coefficients)
    return SimpleNamespace(**_RUN)


def tearDownModule():
    if _RUN:
        _RUN["tmp"].cleanup()


def store_copy(run):
    root = Path(tempfile.mkdtemp(dir=run.base)) / "fits"
    shutil.copytree(run.base / "fits", root)
    return tune.Store(root), root


class EarlyStopRule(unittest.TestCase):
    """OD-18's rule on hand-built traces: F fell by less than tol nats per game over the last 10 iterations."""

    @staticmethod
    def trace(fs):
        return [{"f": f} for f in fs]

    def test_needs_more_than_ten_points(self):
        self.assertFalse(tune.triggered(self.trace([1.0] * 10), 1, 1e-9), "ten points hold no ten-iteration change")
        self.assertTrue(tune.triggered(self.trace([1.0] * 11), 1, 1e-9))

    def test_threshold_is_per_game_and_strict(self):
        n, tol = 1024, 2.0 ** -30
        exact = [1.0] + [1.0 - 2.0 ** -20] * 10
        less = [1.0] + [1.0 - 2.0 ** -21] * 10
        self.assertFalse(tune.triggered(self.trace(exact), n, tol), "a fall of exactly n * tol does not trigger")
        self.assertTrue(tune.triggered(self.trace(less), n, tol))
        self.assertFalse(tune.triggered(self.trace(less), 1, tol), "the same fall on one game is 1024 times larger per game")

    def test_only_the_last_ten_iterations_count(self):
        self.assertTrue(tune.triggered(self.trace([5.0, 4.0] + [1.0] * 11), 1, 1e-9))
        self.assertFalse(tune.triggered(self.trace([1.0] * 5 + [1.0 - k * 1e-3 for k in range(1, 11)]), 1, 1e-9))


class Penalties(unittest.TestCase):
    """kappa = 2**e per class times the empirical-Bayes lambda, or one lambda = 2**e on every column."""

    def setUp(self):
        self.s = SimpleNamespace(layout=Layout(2, 12), pen={"strength_lambda": 12.5, "group_lambda": [100.0 + g for g in range(25)]})

    def test_kappa_scales_the_strengths_and_each_group_class(self):
        cases = {"LR1": {"S": 2}, "LR2": {"S": -3, "A": 2}, "LR2E": {"S": 0, "L": 1, "X": -1},
                 "LR3": {"S": 1, "L": -2, "X": 3, "A": -1}}
        for model, exps in cases.items():
            lam = tune.penalty(self.s, model, exps)
            self.assertEqual(lam.shape, (120 + 25 * 144,))
            np.testing.assert_array_equal(lam[:120], np.full(120, 2.0 ** exps["S"] * 12.5), err_msg=model)
            for g, (a, b, enemy) in enumerate(GROUPS):
                c = "L" if a == b else "X" if enemy else "A"
                if c in exps:
                    np.testing.assert_array_equal(lam[120 + 144 * g:120 + 144 * (g + 1)], np.full(144, 2.0 ** exps[c] * (100.0 + g)),
                                                  err_msg=f"{model} group {g}")

    def test_shared_lambda_is_on_every_column(self):
        for e in (5, -3):
            np.testing.assert_array_equal(tune.penalty(self.s, "LR3shared", {"lam": e}), np.full(120 + 25 * 144, 2.0 ** e))

    def test_key_names_the_model_its_exponents_in_class_order_and_the_mode(self):
        self.assertEqual(tune.key("LR3", {"A": 3, "X": 0, "L": -2, "S": 1}, "early"), "LR3_S+1_L-2_X+0_A+3_early")
        self.assertEqual(tune.key("LR2", {"A": -1, "S": 7}, "tight"), "LR2_S+7_A-1_tight")
        self.assertEqual(tune.key("LR3shared", {"lam": 4}, "tight"), "LR3shared_lam+4_tight")


class FitStore(unittest.TestCase):
    """A saved fit reads back only when its JSON and its theta are both in place and the theta's bytes
    match the hash its JSON holds."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name) / "fits"
        self.store = tune.Store(self.root)
        self.theta = np.random.default_rng(50).normal(size=37)
        self.store.put({"key": "LR1_S+0_early", "exps": {"S": 0}, "validation": np.float64(0.625), "status": np.int64(0)}, self.theta)

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_leaves_no_temporary_file(self):
        r = self.store.record("LR1_S+0_early")
        self.assertEqual({k: r[k] for k in ("key", "exps", "validation", "status")},
                         {"key": "LR1_S+0_early", "exps": {"S": 0}, "validation": 0.625, "status": 0})
        np.testing.assert_array_equal(self.store.theta("LR1_S+0_early"), self.theta)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["LR1_S+0_early.json", "LR1_S+0_early.npy"])
        self.assertIsNone(self.store.record("LR1_S+2_early"))

    def test_changed_theta_is_not_a_saved_fit(self):
        np.save(self.root / "LR1_S+0_early.npy", self.theta + 1e-12)
        self.assertIsNone(self.store.record("LR1_S+0_early"))

    def test_half_a_fit_is_not_a_saved_fit(self):
        (self.root / "LR1_S+0_early.npy").unlink()
        self.assertIsNone(self.store.record("LR1_S+0_early"), "JSON without its theta")
        self.store.put({"key": "LR1_S+0_early", "validation": 0.625}, self.theta)
        (self.root / "LR1_S+0_early.json").unlink()
        self.assertIsNone(self.store.record("LR1_S+0_early"), "theta without its JSON")

    def test_put_replaces_a_fit(self):
        self.store.put({"key": "LR1_S+0_early", "validation": 0.5}, 2 * self.theta)
        self.assertEqual(self.store.record("LR1_S+0_early")["validation"], 0.5)
        np.testing.assert_array_equal(self.store.theta("LR1_S+0_early"), 2 * self.theta)
        self.assertEqual(len(list(self.root.iterdir())), 2)


class ProtocolRules(unittest.TestCase):
    """§5.3's decision rules on hand-built fit stores with computing off. A fit the protocol needs and
    lacks raises tune.Missing with its key, which shows the fit the protocol would run next."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.base = Path(self.tmp.name)
        self.log = tune.Log(self.base / "log")

    def tearDown(self):
        self.tmp.cleanup()

    def tuner(self, values, error=0.0, tight=()):
        store = tune.Store(Path(tempfile.mkdtemp(dir=self.base)))
        for exps, v in values:
            store.put({"key": tune.key("LR1", exps, "early"), "model": "LR1", "exps": exps, "mode": "early", "status": 0,
                       "validation": v}, np.zeros(3))
        for exps, v, early_error in tight:
            store.put({"key": tune.key("LR1", exps, "tight"), "model": "LR1", "exps": exps, "mode": "tight", "status": 0,
                       "validation": v, "early_error": early_error}, np.zeros(3))
        return tune.Tuner(None, store, self.log, 1e-9, error, compute=False)

    def missing(self, call):
        with quiet(), self.assertRaises(tune.Missing) as cm:
            call()
        return cm.exception.args[0]

    def test_margin_is_ten_times_checkpoint_b_error_with_a_floor(self):
        for error, margin in ((0.0, 1e-6), (5e-8, 1e-6), (3e-7, 3e-6), (1.0, 10.0)):
            self.assertAlmostEqual(self.tuner([], error).margin() / margin, 1.0, places=12, msg=str(error))

    def test_decide_takes_the_lowest_loss_and_tightens_only_close_candidates(self):
        a, b, c = {"S": 4}, {"S": 2}, {"S": 0}
        with quiet():
            self.assertEqual(self.tuner([(a, 0.7), (b, 0.4), (c, 0.9)]).decide("LR1", [a, b, c], "three"), b)
            self.assertEqual(self.tuner([(b, 0.5 + 2e-6), (c, 0.5)]).decide("LR1", [b, c], "apart"), c)
        close = self.tuner([(b, 0.5 + 5e-7), (c, 0.5)])
        self.assertEqual(self.missing(lambda: close.decide("LR1", [b, c], "close")), tune.key("LR1", b, "tight"))
        wide = self.tuner([(b, 0.5 + 2e-6), (c, 0.5)], error=1e-6)
        self.assertEqual(self.missing(lambda: wide.decide("LR1", [b, c], "wide margin")), tune.key("LR1", b, "tight"))

    def test_adopt_needs_the_refinement_threshold_and_tightens_near_it(self):
        base, cand = {"S": 0}, {"S": 1}
        with quiet():
            self.assertTrue(self.tuner([(base, 0.5), (cand, 0.5 - 2e-5)]).adopt("LR1", base, cand, "gain 2e-5"))
            self.assertFalse(self.tuner([(base, 0.5), (cand, 0.5 - 5e-6)]).adopt("LR1", base, cand, "gain 5e-6"))
        near = self.tuner([(base, 0.5), (cand, 0.5 - 1e-5 - 3e-7)])
        self.assertEqual(self.missing(lambda: near.adopt("LR1", base, cand, "gain near 1e-5")), tune.key("LR1", base, "tight"))

    def test_a_winning_edge_extends_the_grid_one_factor_4_step(self):
        points = (4, 2, 0, -2, -4)
        weak = self.tuner([({"S": e}, 0.6 + 1e-3 * e) for e in points])
        self.assertEqual(self.missing(lambda: weak.grid("LR1", {"S": 0}, ("S",), points, "sweep", refine=True)),
                         tune.key("LR1", {"S": -6}, "early"))
        strong = self.tuner([({"S": e}, 0.6 - 1e-3 * e) for e in points])
        self.assertEqual(self.missing(lambda: strong.grid("LR1", {"S": 0}, ("S",), points, "sweep", refine=True)),
                         tune.key("LR1", {"S": 6}, "early"))

    def test_extensions_stop_at_the_cap_with_a_flag(self):
        points = (4, 2, 0, -2, -4)
        tu = self.tuner([({"S": e}, 0.6 + 1e-3 * e) for e in points + (-6, -8, -10)])
        next_fit = self.missing(lambda: tu.grid("LR1", {"S": 0}, ("S",), points, "sweep", refine=True))
        self.assertEqual(next_fit, tune.key("LR1", {"S": -9}, "early"), "no fourth extension: the factor-2 step toward -8")
        self.assertEqual(sum(st["step"] == "sweep: grid" for st in tu.steps), tune.MAX_EXTENSIONS + 1)
        self.assertEqual(len(tu.flags), 1)
        self.assertTrue(tu.flags[0].startswith("sweep:") and "-10" in tu.flags[0], tu.flags[0])

    def test_an_interior_best_takes_one_factor_2_step_toward_the_better_neighbour(self):
        points = (4, 2, 0, -2, -4)
        tu = self.tuner([({"S": e}, 0.6 + 1e-3 * abs(e) + (1e-4 if e > 0 else 0.0)) for e in points])
        self.assertEqual(self.missing(lambda: tu.grid("LR1", {"S": 0}, ("S",), points, "sweep", refine=True)),
                         tune.key("LR1", {"S": -1}, "early"))
        self.assertEqual(tu.flags, [])


class CheckpointB(unittest.TestCase):
    """§5.2 on the synthetic world: LR3 at kappa = 1 to the tight stop from the counting solution, the
    early-stop rules read off its trace, and the restart check."""

    @classmethod
    def setUpClass(cls):
        cls.r = synthetic_run()

    def test_every_hard_check_passes(self):
        hard = self.r.full["hard"]
        self.assertEqual(failed(hard), [])
        names = " | ".join(h["check"] for h in hard)
        for name in ("pass cap", "restart check", "tau2 at m = 50", "peak private memory"):
            self.assertIn(name, names)

    def test_rules_are_read_off_the_trace(self):
        full = self.r.full
        n = full["train_games"]
        f = [t[2] for t in full["trace"]]
        val = full["trace_validation"]
        self.assertEqual(len(val), len(f))
        f_star = min(min(f), full["restart"]["f_after"])
        val_star = full["restart"]["validation_after"]
        self.assertEqual((full["f_star"], full["validation_star"]), (f_star, val_star))
        self.assertIsNotNone(full["rules"]["1e-09"], "the synthetic fit triggers the 1e-9 rule")
        for tol in (1e-9, 1e-10):
            rule = full["rules"][f"{tol:g}"]
            i = next((i for i in range(10, len(f)) if (f[i - 10] - f[i]) / n < tol), None)
            if i is None:
                self.assertIsNone(rule)
                continue
            gap, vgap = (f[i] - f_star) / n, abs(val[i] - val_star)
            self.assertEqual(rule["iteration"], i, tol)
            self.assertAlmostEqual(rule["gap"], gap, delta=1e-15)
            self.assertAlmostEqual(rule["validation_gap"], vgap, delta=1e-15)
            self.assertEqual(rule["meets_target"], gap <= 1e-8 and vgap <= 1e-7)
            self.assertAlmostEqual(rule["pass_saving"], 1 - full["trace"][i][0] / full["trace"][-1][0], delta=1e-12)
        rules = full["rules"]
        adopted = next((tol for tol in (1e-9, 1e-10) if rules[f"{tol:g}"] and rules[f"{tol:g}"]["meets_target"]), None)
        self.assertEqual(full["adopted_rule"], adopted)
        first = next((i for i in range(len(f)) if (f[i] - f_star) / n <= 1e-8 and abs(val[i] - val_star) <= 1e-7), None)
        self.assertEqual(None if full["to_target"] is None else full["to_target"]["iteration"], first)

    def test_tight_fit_is_saved_with_its_restart_check(self):
        s, store, full = self.r.s, self.r.store, self.r.full
        r = store.record("LR3_S+0_L+0_X+0_A+0_tight")
        self.assertIsNotNone(r)
        self.assertEqual((r["model"], r["exps"], r["mode"], r["start"]), ("LR3", EB, "tight", "counting"))
        self.assertNotEqual(int(r["status"]), 1, "not ended by the pass cap")
        self.assertTrue(r["restart"]["ok"])
        self.assertLess(r["restart"]["validation_change"], 1e-9)
        theta = store.theta(r["key"])
        self.assertAlmostEqual(validation_loss(s, "LR3", theta), r["validation"], delta=1e-12)
        pr = train_problem(s, "LR3", EB)
        self.assertLess(abs(logistic.loss_grad(pr, theta)[0] - r["f"]) / r["f"], 1e-12)
        warm = q14.warm_start(s.layout, MODELS["LR3"], s.counts, 50.0)
        f_warm = logistic.loss_grad(pr, warm)[0]
        self.assertLess(abs(full["trace"][0][2] - f_warm) / f_warm, 1e-12, "the trace starts at the counting solution")
        self.assertGreater(f_warm, r["f"])

    def test_restart_check_passes_at_the_optimum_and_fails_far_from_it(self):
        s, store = self.r.s, self.r.store
        pr = train_problem(s, "LR3", EB)
        starts = {"tight": store.theta("LR3_S+0_L+0_X+0_A+0_tight"), "counting": q14.warm_start(s.layout, MODELS["LR3"], s.counts, 50.0)}
        for name, theta in starts.items():
            f, val = logistic.loss_grad(pr, theta)[0], validation_loss(s, "LR3", theta)
            with quiet():
                check, theta2 = tune.restart(s, "LR3", EB, theta, f, val)
            val2 = validation_loss(s, "LR3", theta2)
            self.assertLessEqual(check["iterations"], 50, name)
            self.assertAlmostEqual(check["validation_after"], val2, delta=1e-12, msg=name)
            self.assertAlmostEqual(check["validation_change"], abs(val2 - val), delta=1e-12, msg=name)
            self.assertLess(abs(check["f_after"] - logistic.loss_grad(pr, theta2)[0]) / f, 1e-12, name)
            self.assertEqual(check["max_theta_change"], float(np.abs(theta2 - theta).max()), name)
            self.assertEqual(check["ok"], abs(val2 - val) < 1e-9, name)
            self.assertEqual(check["ok"], name == "tight", name)


class Tuning(unittest.TestCase):
    """§5.3 on the synthetic world: warm starts, grids, decisions, the final fits and their nested
    checks, and the replay and resume of the fit store."""

    @classmethod
    def setUpClass(cls):
        cls.r = synthetic_run()
        cls.t = cls.r.tuning

    def test_hard_checks_and_final_fits(self):
        s, store, t = self.r.s, self.r.store, self.t
        self.assertEqual(failed(t["hard"]), [])
        self.assertEqual(len(t["nested"]), 4)
        guaranteed = [row for row in t["nested"] if row["matched_penalties"] and row["both_tight"]]
        self.assertEqual(sum(h["check"].startswith("nested training objective") for h in t["hard"]), len(guaranteed))
        self.assertFalse(any(h["check"].startswith("nested:") for h in t["hard"]), "validation nesting is a diagnostic (D-084)")
        self.assertTrue(t["complete"])
        val = {}
        for m in LR:
            final = t["finals"][m]
            self.assertEqual(final["key"], tune.key(m, t["selected"][m], "tight"))
            self.assertTrue(final["restart"]["ok"], m)
            val[m] = validation_loss(s, m, store.theta(final["key"]))
            self.assertAlmostEqual(val[m], final["validation"], delta=1e-12, msg=m)
        for row in t["nested"]:
            self.assertAlmostEqual(row["validation_difference"], val[row["larger"]] - val[row["smaller"]], delta=1e-12)
            if row["matched_penalties"] and row["both_tight"]:
                f_big, f_small = t["finals"][row["larger"]]["f"], t["finals"][row["smaller"]]["f"]
                self.assertLessEqual(f_big, f_small + tune.NESTED_TOLERANCE * len(s.data.train.y),
                                     f"{row['larger']} nests {row['smaller']} at matched penalties")

    def test_early_stop_errors_are_recorded_once_per_tightened_configuration(self):
        expected = {}
        for p in sorted((self.r.base / "fits").glob("*_tight.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if "early_error" in rec:
                expected[rec["key"]] = abs(rec["early_validation"] - rec["validation"])
        self.assertTrue(expected, "the final fits are tightened from early fits")
        self.assertEqual(set(self.t["errors"]), set(expected))
        for k, v in expected.items():
            self.assertAlmostEqual(self.t["errors"][k], v, delta=1e-15, msg=k)

    def test_first_fit_from_counting_later_fits_from_the_nearest_fitted_neighbour(self):
        self.assertIsNotNone(self.t["rule"], "tuning fits stop early, so every configuration has an early fit")
        for m, runs in self.t["fits"].items():
            for i, f in enumerate(runs):
                early, tight = f["early"], f["tight"]
                if tight is not None:
                    self.assertEqual(tight["start"], tune.key(m, f["exps"], "early"), "a tight fit runs on from its early fit")
                if i == 0:
                    self.assertEqual(early["start"], "counting", m)
                    continue
                j = -min((sum(abs(runs[j]["exps"][c] - f["exps"][c]) for c in f["exps"]), -j) for j in range(i))[1]
                self.assertIn(early["start"], {tune.key(m, runs[j]["exps"], mode) for mode in ("early", "tight")}, (m, f["exps"]))

    def test_sweeps_run_strong_to_weak_and_interactions_at_lr1_kappa_s(self):
        t = self.t
        self.assertEqual([f["exps"]["S"] for f in t["fits"]["LR1"]][:5], [4, 2, 0, -2, -4])
        shared = [f["exps"]["lam"] for f in t["fits"]["LR3shared"]][:5]
        self.assertEqual(np.diff(shared).tolist(), [-2] * 4, "a factor-4 grid from strong to weak")
        s1 = t["selected"]["LR1"]["S"]
        for m, cls in (("LR2", ("A",)), ("LR2E", ("L", "X")), ("LR3", ("L", "X", "A"))):
            first = [f["exps"] for f in t["fits"][m]][:4]
            self.assertEqual([e[cls[0]] for e in first], [4, 2, 0, -2], m)
            grid = [st for st in t["steps"] if st["step"] == f"{m} kappa_I: grid"]
            self.assertTrue(grid, m)
            for e in first + [c for st in grid for c in st["candidates"]]:
                self.assertEqual(e["S"], s1, m)
                self.assertEqual(len({e[c] for c in cls}), 1, f"{m}: the interaction classes move together")

    def test_every_decision_takes_the_lowest_recomputed_validation_loss(self):
        s, store, t = self.r.s, self.r.store, self.t
        chosen = [st for st in t["steps"] if "chosen" in st]
        self.assertGreater(len(chosen), 10)
        last = {}
        for st in chosen:
            m = st["model"]
            vals = [validation_loss(s, m, store.theta(tune.key(m, c, "tight" if tight else "early")))
                    for c, tight in zip(st["candidates"], st["tight"])]
            np.testing.assert_allclose(vals, st["validation"], rtol=0, atol=1e-12, err_msg=st["step"])
            self.assertEqual(st["chosen"], st["candidates"][int(np.argmin(vals))], st["step"])
            last[st["step"].split(":")[0]] = st["chosen"]
        sel = t["selected"]
        self.assertEqual(sel["LR1"], last["LR1 kappa_S"])
        self.assertEqual(sel["LR2"], last["LR2 kappa_S"])
        self.assertEqual(sel["LR2E"], last["LR2E kappa_S"])
        self.assertEqual(sel["LR3_before_refinement"], last["LR3 kappa_S"])
        self.assertEqual(sel["LR3shared"], last["LR3shared lambda"])

        def losses(exps):
            return {validation_loss(s, "LR3", store.theta(k)) for k in (tune.key("LR3", exps, mode) for mode in ("early", "tight"))
                    if store.record(k)}

        base = sel["LR3_before_refinement"]
        adopts = [st for st in t["steps"] if "adopted" in st]
        self.assertGreaterEqual(len(adopts), 3, "at least one refinement decision per class")
        for st in adopts:
            self.assertEqual(st["base"], base)
            gains = [b - c for b in losses(st["base"]) for c in losses(st["candidate"])]
            self.assertLess(min(abs(g - st["gain"]) for g in gains), 1e-12, st["step"])
            self.assertEqual(st["adopted"], st["gain"] >= 1e-5, st["step"])
            if st["adopted"]:
                base = st["candidate"]
        self.assertEqual(sel["LR3"], base)

    def test_a_winning_grid_edge_extends_one_factor_4_step_up_to_the_cap(self):
        t = self.t
        sweeps = {}
        for st in t["steps"]:
            if st["step"].endswith(": grid"):
                sweeps.setdefault(st["step"][:-len(": grid")], []).append(st)
        extended = capped = 0
        for why, steps in sweeps.items():
            for prev, nxt in zip(steps, steps[1:]):
                moving = [c for c in prev["candidates"][0] if len({x[c] for x in prev["candidates"]}) > 1]
                values = [x[moving[0]] for x in prev["candidates"]]
                best = prev["chosen"][moving[0]]
                self.assertIn(best, (max(values), min(values)), f"{why}: extended only from an edge")
                beyond = {**prev["chosen"], **{c: best + (2 if best == max(values) else -2) for c in moving}}
                self.assertEqual(nxt["candidates"], prev["candidates"] + [beyond], why)
            extended += len(steps) > 1
            last = steps[-1]
            moving = [c for c in last["candidates"][0] if len({x[c] for x in last["candidates"]}) > 1]
            values = [x[moving[0]] for x in last["candidates"]]
            at_edge = last["chosen"][moving[0]] in (max(values), min(values))
            flagged = any(f.startswith(f"{why}:") for f in t["flags"])
            self.assertEqual(flagged, at_edge, why)
            if at_edge:
                capped += 1
                self.assertEqual(len(steps), tune.MAX_EXTENSIONS + 1, why)
        self.assertGreater(extended, capped, "some sweep extended and stopped inside its grid")
        self.assertGreater(capped, 0, "the synthetic world pushes some kappa_S past the cap")

    def test_replay_without_computing_takes_the_same_decisions_and_writes_nothing(self):
        s, full, t = self.r.s, self.r.full, self.t
        store, root = store_copy(self.r)
        log = tune.Log(root.parent / "replay.log")
        before = mtimes(root)
        init = tune.Tuner.__init__

        def replay(tuner, *args, **kwargs):
            init(tuner, *args, **{**kwargs, "compute": False})

        with mock.patch.object(tune.Tuner, "__init__", replay):
            with quiet():
                again = tune.tune(s, store, log, full)
            self.assertEqual(again["selected"], t["selected"])
            self.assertEqual(decisions(again), decisions(t))
            self.assertEqual(mtimes(root), before)
            victim = tune.key("LR1", {"S": -4}, "early")
            for suffix in (".json", ".npy"):
                (root / f"{victim}{suffix}").unlink()
            with quiet(), self.assertRaises(tune.Missing) as cm:
                tune.tune(s, store, log, full)
        self.assertEqual(cm.exception.args[0], victim)

    def test_resume_recomputes_only_the_missing_fit(self):
        s, full, t = self.r.s, self.r.full, self.t
        store, root = store_copy(self.r)
        victim = tune.key("LR2E", {"S": t["selected"]["LR1"]["S"], "L": 0, "X": 0}, "early")
        old = store.record(victim)
        self.assertIsNotNone(old)
        for suffix in (".json", ".npy"):
            (root / f"{victim}{suffix}").unlink()
        before = mtimes(root)
        with quiet():
            again = tune.tune(s, store, tune.Log(root.parent / "resume.log"), full)
        after = mtimes(root)
        self.assertEqual(set(after), set(before) | {f"{victim}.json", f"{victim}.npy"})
        self.assertEqual({k: v for k, v in after.items() if k in before}, before, "no other fit was rewritten")
        self.assertEqual(store.record(victim)["theta_sha256"], old["theta_sha256"], "refitted from the same neighbour, bit for bit")
        self.assertEqual(again["selected"], t["selected"])
        self.assertEqual(decisions(again), decisions(t))

    def test_a_large_margin_takes_every_decision_on_tight_fits(self):
        store, root = store_copy(self.r)
        with quiet():
            tu = tune.Tuner(self.r.s, store, tune.Log(root.parent / "margin.log"), self.t["rule"], 1.0)
            tu.lr1()
        self.assertEqual(tu.margin(), 10.0)
        chosen = [st for st in tu.steps if "chosen" in st]
        self.assertTrue(chosen)
        for st in chosen:
            self.assertTrue(all(st["tight"]), st["step"])
            for c, v in zip(st["candidates"], st["validation"]):
                r = store.record(tune.key("LR1", c, "tight"))
                self.assertIsNotNone(r, c)
                self.assertEqual(v, r["validation"])


class Evaluation(unittest.TestCase):
    """§5.4 on the synthetic world: paired differences and Shapley shares recomputed game by game from the
    saved coefficients, and the slope-fitted variants."""

    @classmethod
    def setUpClass(cls):
        cls.r = synthetic_run()
        cls.v = cls.r.validation

    def test_hard_checks_and_the_configurations_scored(self):
        v, t = self.v, self.r.tuning
        self.assertEqual(failed(v["hard"]), [])
        names = [h["check"] for h in v["hard"]]
        self.assertEqual(sum("rescored validation loss equals the fit's record" in n for n in names), 8)
        self.assertEqual(len(v["nested"]), 4)
        self.assertFalse(any(n.startswith("nested:") for n in names), "validation nesting is a diagnostic (D-084)")
        guaranteed = [row for row in v["nested"] if row["matched_penalties"] and row["both_tight"]]
        self.assertEqual(sum(n.startswith("nested training objective") for n in names), len(guaranteed))
        self.assertTrue(any(n.startswith("swap antisymmetry") for n in names))
        for m in LR:
            self.assertEqual(v["configs"][m], {"key": tune.key(m, t["selected"][m], "tight"), "exps": t["selected"][m], "mode": "tight"})
        self.assertEqual(v["configs"]["LR3_eb"]["exps"], EB)
        self.assertEqual(v["configs"]["LR1_eb"]["exps"], {"S": 0})
        self.assertEqual(v["configs"]["LR3_unrefined"]["exps"], t["selected"]["LR3_before_refinement"])

    def test_paired_differences_and_shapley_shares_from_the_saved_coefficients(self):
        s, store, t, v = self.r.s, self.r.store, self.r.tuning, self.v
        y = s.data.validation.y
        base = s.counts.alpha[s.data.validation.platform]
        loss = {"baseline": log_loss(base, y), **{f: log_loss(z, y) for f, z in self.r.cz.items()}}
        for m in LR:
            loss[m] = log_loss(validation_logits(s, m, store.theta(t["finals"][m]["key"])), y)
            self.assertAlmostEqual(v["models"][m]["validation_log_loss"], loss[m].mean(), delta=1e-12, msg=m)
        loss["LR3_eb"] = log_loss(validation_logits(s, "LR3", store.theta("LR3_S+0_L+0_X+0_A+0_tight")), y)
        pairs = {"LR3 - LR1": ("LR3", "LR1"), "LR1 - baseline": ("LR1", "baseline"), "LR3 - LR3shared": ("LR3", "LR3shared"),
                 "LR3 - LR3_eb": ("LR3", "LR3_eb"), "LR3 - pooled": ("LR3", "pooled"),
                 "count_pairs - count_strength": ("count_pairs", "count_strength")}
        for label, (a, b) in pairs.items():
            self.assertAlmostEqual(v["paired"][label]["value"], float(np.mean(loss[b] - loss[a])), delta=1e-12, msg=label)
        ally = 0.5 * ((loss["LR1"] - loss["LR2"]) + (loss["LR2E"] - loss["LR3"]))
        enemy = 0.5 * ((loss["LR1"] - loss["LR2E"]) + (loss["LR2"] - loss["LR3"]))
        sh = v["shapley"]
        self.assertAlmostEqual(sh["ally"]["value"], ally.mean(), delta=1e-12)
        self.assertAlmostEqual(sh["enemy"]["value"], enemy.mean(), delta=1e-12)
        self.assertAlmostEqual(sh["ally"]["value"] + sh["enemy"]["value"], v["paired"]["LR3 - LR1"]["value"], delta=1e-12)
        self.assertLess(sh["sum_minus_LR3_gain_over_LR1"], 1e-12)

    def test_slope_fitted_variants_only_when_the_slope_interval_excludes_one(self):
        s, store, t, v = self.r.s, self.r.store, self.r.tuning, self.v
        y = s.data.validation.y
        base = s.counts.alpha[s.data.validation.platform]
        present = [m for m in LR if v["models"][m]["calibration"]["slope"]["high"] < 0.98
                   or v["models"][m]["calibration"]["slope"]["low"] > 1.02]
        self.assertEqual(sorted(k for k in v["models"] if k.endswith("_slope")), sorted(f"{m}_slope" for m in present))
        self.assertTrue(0 < len(present) < len(LR), "the synthetic world has both cases")
        for m in present:
            fitted = v["models"][f"{m}_slope"]
            h = validation_logits(s, m, store.theta(t["finals"][m]["key"])) - base
            z = base + fitted["slope_fitted"] * h
            self.assertLess(abs(np.sum(h * (y - sigmoid(z)))) / np.sum(np.abs(h)), 1e-9, f"{m}: the slope maximizes the likelihood")
            self.assertAlmostEqual(fitted["validation_log_loss"], log_loss(z, y).mean(), delta=1e-12)
            self.assertLessEqual(fitted["validation_log_loss"], v["models"][m]["validation_log_loss"])


class Coefficients(unittest.TestCase):
    """The coefficient analysis (§4.1, §5.4): the gauge fix, components of hand-built tables, the weighted
    correlation and count_pairs' tables averaged over patches."""

    def test_gauge_fix_changes_no_logit(self):
        c = synthetic_run().coefficients
        self.assertEqual(failed(c["hard"]), [])
        self.assertEqual(sum("gauge fix changes no validation logit" in h["check"] for h in c["hard"]), 6)
        for name, m in c["models"].items():
            self.assertLess(m["max_logit_change"], 1e-9, name)

    def test_components_count_the_free_constants_of_a_table(self):
        lane = np.zeros((6, 6))
        self.assertEqual(evaluate.components(lane, True), 0, "an empty table")
        lane[0, 1], lane[2, 3] = 3, 4
        self.assertEqual(evaluate.components(lane, True), 2, "champions 4 and 5 are unseen and add nothing")
        lane[1, 2] = 1
        self.assertEqual(evaluate.components(lane, True), 1)
        pair = np.zeros((6, 6))
        self.assertEqual(evaluate.components(pair, False), 0, "an empty table")
        pair[0, 1] = pair[1, 0] = 1
        self.assertEqual(evaluate.components(pair, False), 2, "a champion in role a and in role b are two nodes")
        pair[0, 0] = 1
        self.assertEqual(evaluate.components(pair, False), 1)
        pair[4, 5] = 2
        self.assertEqual(evaluate.components(pair, False), 2)

    def test_weighted_correlation(self):
        rng = np.random.default_rng(51)
        a = rng.normal(size=40)
        b = rng.normal(size=40) + 0.5 * a
        w = rng.integers(1, 5, 40)
        self.assertAlmostEqual(evaluate.weighted_corr(a, b, np.ones(40)), np.corrcoef(a, b)[0, 1], delta=1e-12)
        self.assertAlmostEqual(evaluate.weighted_corr(a, b, w.astype(float)), np.corrcoef(np.repeat(a, w), np.repeat(b, w))[0, 1],
                               delta=1e-12, msg="integer weights repeat a cell")
        self.assertAlmostEqual(evaluate.weighted_corr(a, 3 * a - 1, w.astype(float)), 1.0, delta=1e-12)

    def test_count_pairs_tables_average_each_patch_cell_by_its_games(self):
        """Each patch's residual is read the way count_pairs reads it for a game: through counting.gather
        and counting.parts, for a game with the pair's two champions in the term's two slots."""
        s = synthetic_run().s
        P, K = s.layout
        t2 = counting.tau2(s.counts, 50.0)
        got = evaluate.count_pairs_tables(s, 50.0, t2)
        x, y = (a.ravel() for a in np.meshgrid(np.arange(K), np.arange(K), indexing="ij"))
        for g in range(len(GROUPS)):
            t = next(t for t, (i, j, h) in enumerate(counting.TERMS) if h == g and i < 5)
            i, j, _ = counting.TERMS[t]
            champ = np.zeros((K * K, 10), np.int64)
            champ[:, i], champ[:, j] = x, y
            R = np.stack([counting.parts(counting.gather(s.counts, champ, np.full(K * K, p)), 50.0, t2).pairs[:, t] for p in range(P)])
            n = s.counts.pair_n[g][:, x, y]
            expected = np.divide((n * R).sum(0), n.sum(0), out=np.zeros(K * K), where=n.sum(0) > 0)
            np.testing.assert_allclose(got[g].ravel(), expected, rtol=0, atol=1e-12, err_msg=f"group {g}")
            self.assertTrue((n.sum(0) > 0).any() and np.abs(expected).max() > 0, f"group {g} has seen cells")


class Reports(unittest.TestCase):
    """The markdown of full_run.json, tuning.json, validation.json and coefficients.json, read back from disk."""

    def test_each_renderer_reports_its_hard_checks(self):
        r = synthetic_run()
        out = {}
        for name in ("full", "tuning", "validation", "coefficients"):
            path = r.base / f"{name}.json"
            q14.write(getattr(r, name), path)
            out[name] = json.loads(path.read_text(encoding="utf-8"))
        md = {"full_run": report.render_full_run(out["full"]), "tuning": report.render_tuning(out["tuning"]),
              "validation": report.render_validation(out["validation"]), "coefficients": report.render_coefficients(out["coefficients"])}
        for name, text in md.items():
            self.assertIn("## Hard checks", text, name)
            self.assertEqual([line for line in text.splitlines() if "**NO**" in line and SHARED_PEAK not in line], [], name)
        self.assertIn("**Passed.**", md["full_run"])
        self.assertIn(f"Adopted for tuning: the {out['full']['adopted_rule']:g} rule", md["full_run"])
        self.assertTrue(out["tuning"]["flags"])
        for flag in out["tuning"]["flags"]:
            self.assertIn(f"- {flag}", md["tuning"])
        self.assertIn("Allies, φ_A", md["validation"])
        self.assertIn("## The gauge fix", md["coefficients"])


if __name__ == "__main__":
    unittest.main()
