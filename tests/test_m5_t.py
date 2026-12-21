"""The targeted hybrid study (scripts/q1_4/m5_t.py, m5_t_eval.py): the convex form's penalties and the control against the models
they stand for, the staged search on a stub whose validation losses are written down, §5.1's rule row by row, the plan, and
every stage end to end on synthetic P0 arrays. Expected values come from docs/research/Q1.4_M5T.md §3 and §5.1."""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_d, m5_guard, m5_t, m5_t_eval, m5_t_split, m5_torch, tune
from src import logistic, lowrank
from src.engine import artifact, value
from src.evaluation import calibration, sigmoid
from src.logistic import GROUPS
from tests.test_logistic import p0_arrays
from tests.test_m5 import counting_passes, reference_tau2, shared
from tests.test_m5_d import Stub, quiet

REPO = Path(__file__).resolve().parents[1]
FAM = m5_d.Family("M52F", "from_lr3", None, 1e-9, 0.0)


def hybrid(eR=0, eF=2, eS=0) -> m5.Config:
    return m5.Config("M52F", k=0, eF=eF, eS=eS, eR=eR)


class SearchStub(Stub, m5_t.HybridStudy):
    pass


class Search(unittest.TestCase):
    def search(self, loss):
        st = SearchStub(loss)
        st.hybrid_family = lambda: FAM
        return st, st.select()

    def test_an_optimum_at_the_centre_takes_seven_fits_and_no_recheck(self):
        st, best = self.search(lambda c: 0.6 + 1e-4 * (abs(c.eR) + abs(c.eF - 2) + abs(c.eS)))
        self.assertEqual(best, hybrid())
        self.assertEqual({(c.eR, c.eF, c.eS) for c in st.done["M52F"]} | {(0, 2, 0)},
                         {(0, 2, 0), (-1, 2, 0), (1, 2, 0), (0, 1, 0), (0, 3, 0), (0, 2, -2), (0, 2, 2)})
        self.assertEqual(st.flags, [])

    def test_a_moved_factor_penalty_brings_the_residual_penalty_back(self):
        st, best = self.search(lambda c: 0.6 + 1e-4 * (2 * abs(c.eF - 3) + abs(c.eR - (1 if c.eF == 3 else 0)) + abs(c.eS)))
        self.assertEqual(best, hybrid(eR=1, eF=3), "kappa_R's best value moves with kappa_F, and only the recheck can see it")
        self.assertIn(hybrid(eF=4), st.done["M52F"], "one step past the winning edge")

    def test_a_gain_below_the_threshold_moves_nothing(self):
        _, best = self.search(lambda c: 0.6 - 9e-6 * (c.eR == 1))
        self.assertEqual(best, hybrid())

    def test_an_edge_that_keeps_winning_is_flagged_after_three_extensions(self):
        st, best = self.search(lambda c: 0.6 - 1e-4 * c.eR + 1e-3 * (abs(c.eF - 2) + abs(c.eS)))
        self.assertEqual(best.eR, 4, "one step and three extensions")
        self.assertEqual(len(st.flags), 1)
        self.assertTrue(st.flags[0].startswith("M5.2F kappa_R"))

    def test_a_recheck_that_finds_the_edge_interior_drops_its_flag(self):
        def loss(c):
            optimum = 9 if c.eF == 2 else 4
            return 0.6 + 1e-4 * abs(c.eR - optimum) + 1e-2 * abs(c.eF - 3) + 1e-2 * abs(c.eS)
        st, best = self.search(loss)
        self.assertEqual(best, hybrid(eR=4, eF=3))
        self.assertEqual(st.flags, [], "kappa_R stopped at its last extension, then both neighbours lost at the new kappa_F")

    def test_a_settled_search_repeats_without_new_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = SearchStub(lambda c: 0.6)
            st.sc = types.SimpleNamespace(name="stub", scale="full", store=types.SimpleNamespace(root=Path(tmp)))
            rounds = []

            def search():
                rounds.append(st.flags)
                if len(rounds) < 3:
                    (Path(tmp) / f"{len(rounds)}.npy").write_text("")
                return len(rounds)
            self.assertEqual(st.settled(search), 3, "two rounds fitted something, the third did not")
            with self.assertRaises(SystemExit):
                st.settled(lambda: (Path(tmp) / f"x{len(list(Path(tmp).iterdir()))}.npy").write_text(""))


class CrossCap(unittest.TestCase):
    def test_the_cap_leaves_every_table_s_rank_below_it(self):
        ranks = np.zeros(len(GROUPS), dtype=int)
        self.assertEqual(m5_t.cross_cap(ranks), 32, "never below M5.1's largest k")
        for lane, cross, k in ((62, 31, 32), (64, 0, 48), (56, 32, 48), (56, 37, 48), (0, 48, 64)):
            ranks[0], ranks[5] = lane, cross
            self.assertEqual(m5_t.cross_cap(ranks), k)
            self.assertTrue(lane < 2 * k and cross < k)

    def test_the_study_takes_a_wider_cap_for_the_hybrid_only(self):
        st = SearchStub(lambda c: 0.6)
        check = lambda cfg: m5_t.HybridStudy.check(st, cfg, False)
        st.sc = types.SimpleNamespace(name="stub", scale="full")
        self.assertEqual(check(m5.Config("M52F", k=48, eF=2)).k, 48)
        for bad in (m5.Config("M52F", k=40, eF=2), m5.Config("M51", k=48, eF=2), m5.Config("M52F", k=48, eF=99)):
            with self.assertRaises(ValueError):
                check(bad)


class VerifyMemory(unittest.TestCase):
    """Windows charges GPU memory to the process, so no device copy or cached block may outlive its use (D-121)."""

    def certified(self, held: bool) -> list[tuple[bool, int]]:
        """(whether the device copy was alive, how often the cache had been emptied) when the certificate ran, for a study
        that already holds its games on the device (a fresh fit) or does not (a replay)."""
        _, s, ref = shared()
        s = s._replace(mu_eb=np.ones(len(GROUPS)))
        cx = types.SimpleNamespace(log=lambda *_: None, gpu=True, hard=[], scopes={})
        st = m5_t.HybridStudy(cx, m5_d.Scope("full", s, ref, None, "full", {}), True, compute=False)
        cfg, copies, emptied, seen = hybrid(), [], [], []

        class Device:
            torch = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: emptied.append(1)))

            def __init__(self, *_):
                copies.append(weakref.ref(self))
        phi = m5.spectral_start(st.spec(cfg), ref)[0]
        f = lowrank.objective(st.spec(cfg), lowrank.cpu_pass(m5.train_problem(s, st.spec(cfg)), 1), phi)[0]
        record, real = {"device": "cuda", "f": f, "status": 0, "restart": {"ok": True, "validation_change": 0.0}}, lowrank.certify
        with mock.patch.object(m5_torch, "DevicePass", Device), mock.patch.object(m5, "gpu_compare", lambda *a, **k: {}), \
                mock.patch.object(m5, "gpu_checks", lambda c: []), \
                mock.patch.object(lowrank, "certify", lambda *a, **k: seen.append((copies[0]() is not None, len(emptied))) or real(*a, **k)):
            if held:
                st._device = Device()
            st.verify(cfg, phi, record, "x", certify=True, allow_cap=False)
        self.assertEqual(len(copies), 1, "one copy of the games")
        return seen

    def test_a_fresh_fit_releases_its_copy_before_the_certificate(self):
        self.assertEqual(self.certified(held=True), [(False, 1)])

    def test_a_replay_releases_the_copy_it_made_before_the_certificate(self):
        self.assertEqual(self.certified(held=False), [(False, 1)])


class Scales(unittest.TestCase):
    def test_two_columns_give_the_calibration_fit(self):
        rng = np.random.default_rng(3)
        z = rng.normal(0, 0.4, 5_000)
        y = rng.random(5_000) < sigmoid(0.05 + 0.8 * z)
        want = calibration(sigmoid(z), y)
        got = m5_t_eval.scales(np.column_stack([np.ones(5_000), z]), np.zeros(5_000), y, chunk=777)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a.value, b.value, places=8)
            np.testing.assert_allclose(a.influence, b.influence, atol=1e-6)

    def test_a_noise_part_scales_to_zero_and_a_true_part_to_one(self):
        rng = np.random.default_rng(4)
        n = 200_000
        base, true, noise = rng.normal(0, 0.1, n), rng.normal(0, 0.4, n), rng.normal(0, 0.4, n)
        y = rng.random(n) < sigmoid(base + true)
        _, a, b = m5_t_eval.scales(np.column_stack([np.ones(n), true, noise]), base, y)
        self.assertAlmostEqual(a.value, 1.0, delta=0.05)
        self.assertAlmostEqual(b.value, 0.0, delta=0.05)


class ResidualPieces(unittest.TestCase):
    def test_the_slice_is_tau_times_each_shared_direction_and_the_pieces_add_up(self):
        _, s, _ = shared()
        spec = m5_t.hybrid_spec(s._replace(mu_eb=np.full(len(GROUPS), 40.0)), hybrid())
        phi = np.random.default_rng(5).normal(0, 0.6, spec.layout.size)
        L, R = lowrank.decompose(spec, phi)
        p = m5_t_split.pieces(spec, phi)
        np.testing.assert_allclose(p["L"] + p["inside"] + p["outside"], L + R, atol=1e-12)
        kept = 0
        for g, (U, _, V) in enumerate(lowrank.support(spec, phi)):
            kept += U.shape[1]
            np.testing.assert_allclose(p["inside"][g], spec.gamma[g] / spec.mu[g] * U @ V.T, atol=1e-9, err_msg="Q1.4_M5 2.7: R holds a slice of size tau of every kept direction")
        self.assertGreater(kept, 0)


class PlayerNames(unittest.TestCase):
    def test_names_that_players_see(self):
        self.assertEqual([m5_t_eval.champion_name(k) for k in ("FiddleSticks", "Renata", "MonkeyKing", "Kaisa", "Ahri")],
                         ["Fiddlesticks", "Renata Glasc", "Wukong", "Kai'Sa", "Ahri"])


class CachedPenalty(unittest.TestCase):
    def test_a_second_study_of_the_scope_gets_the_cached_residual_penalty(self):
        _, s, ref = shared()
        mu = np.linspace(10.0, 100.0, len(GROUPS))
        cx = types.SimpleNamespace(log=lambda *_: None, gpu=False, hard=[], scopes={("full", "penalty"): {"mu_eb": mu.tolist(), "rule": "linear", "config": "x"}})
        st = m5_t.HybridStudy(cx, m5_d.Scope("full", s, ref, None, "full", {}), False, compute=False)
        m5_t.penalty(cx, st)
        np.testing.assert_array_equal(st.sc.s.mu_eb, mu)
        np.testing.assert_array_equal(st.spec(hybrid(eR=1)).mu, 2 * mu)


class Penalties(unittest.TestCase):
    def test_the_convex_form_carries_the_factorized_form_s_penalties(self):
        _, s, _ = shared()
        s = s._replace(mu_eb=np.linspace(50.0, 5_000.0, len(GROUPS)))
        a, b = m5_t.hybrid_spec(s, hybrid(eR=1, eF=2, eS=-2)), m5.spec_for(s, m5.Config("M52F", k=16, eF=2, eS=-2, eR=1))
        self.assertEqual((a.form, a.k, b.form), ("convex", 0, "factorized"))
        np.testing.assert_array_equal(a.gamma, b.gamma)
        np.testing.assert_array_equal(a.mu, b.mu)
        self.assertEqual(a.strength_lambda, b.strength_lambda)

    def test_both_forms_reach_one_optimum_when_the_cap_does_not_bind(self):
        _, s, ref = shared()
        cfg = hybrid(eF=1)
        spec_c, spec_f = m5_t.hybrid_spec(s, cfg), m5.spec_for(s, cfg._replace(k=8))
        phi_c, _ = m5.fit(s, spec_c, "c", *m5.spectral_start(spec_c, ref))
        phi_f, _ = m5.fit(s, spec_f, "f", *m5.spectral_start(spec_f, ref))
        out = m5_t.equivalence(s, spec_c, phi_c, spec_f, phi_f, "test")
        self.assertEqual([c["check"] for c in out["checks"] if not c["ok"]], [])
        self.assertGreater(max(out["ranks_convex"]), 0, "the comparison has shared structure to recover")
        self.assertLess(out["components"]["shared L"]["max_difference"], 1e-3)
        self.assertLess(out["prediction"]["max_probability_difference"], 1e-4)

    def test_a_binding_cap_fails_the_equivalence(self):
        _, s, ref = shared()
        cfg = hybrid(eF=-3)
        spec_c, spec_f = m5_t.hybrid_spec(s, cfg), m5.spec_for(s, cfg._replace(k=1))
        phi_c, _ = m5.fit(s, spec_c, "c", *m5.spectral_start(spec_c, ref))
        phi_f, _ = m5.fit(s, spec_f, "f", *m5.spectral_start(spec_f, ref))
        out = m5_t.equivalence(s, spec_c, phi_c, spec_f, phi_f, "test")
        failed = {c["check"] for c in out["checks"] if not c["ok"]}
        self.assertTrue(any("cap" in c for c in failed), failed)
        self.assertGreater(out["gap_per_game"], m5.EQUIVALENCE_GAP, "the capped model cannot reach the convex optimum")

    def test_the_control_is_lr3_under_the_pooled_ridge(self):
        _, s, ref = shared()
        with tempfile.TemporaryDirectory() as tmp, quiet():
            cx = types.SimpleNamespace(root=Path(tmp), log=lambda *_: None, gpu=False, scopes={}, hard=[])
            sc = m5_d.Scope("full", s, ref, tune.Store(Path(tmp) / "x"), "full", {"exps": m5.SELECTED})
            ct = m5_t.control_study(cx, sc, True, "control")
            cfg = m5_t.control_cfg(0, -1)
            phi, r = ct.final(m5_d.Family("M52", "from_lr3", ct.from_lr3, None, 0.0), cfg)
            checks = m5_t.control_checks(ct, cfg, phi, r, "control")
        self.assertEqual([c["check"] for c in checks if not c["ok"]], [])
        pooled_pen = {**s.base.pen, "group_lambda": ct.sc.s.mu_eb.tolist()}
        theta, _ = tune.fit(s.base._replace(pen=pooled_pen), "LR3", m5.SELECTED, tune.counting_start(s.base, "LR3"), None, "counting")
        np.testing.assert_allclose(phi, theta, atol=1e-4, err_msg="LR3's own code at half the pooled penalty finds the same coefficients")


def interval(value, half=2e-5):
    return {"value": value, "low": value - half, "high": value + half}


class Rule(unittest.TestCase):
    """§5.1's table. Differences are in nats per game; delta is 1e-4."""

    def choose(self, hybrid_lr3, control_lr3, hybrid_control, thin=0.0, structure=False, gates=(True, True)):
        paired = {"M5.2F - LR3": interval(hybrid_lr3), "control - LR3": interval(control_lr3), "M5.2F - control": interval(hybrid_control)}
        return m5_t_eval.decide({"M5.2F": gates[0], "control": gates[1]}, paired, interval(thin), structure)["selected"]

    def test_the_rows_of_the_decision_table(self):
        self.assertEqual(self.choose(2e-4, 5e-5, 1.5e-4), "M5.2F", "it beats LR3 and the control")
        self.assertEqual(self.choose(2e-4, 2e-4, 0.0, structure=True), "M5.2F", "a tie with the control, usable structure")
        self.assertEqual(self.choose(2e-4, 2e-4, 0.0), "control", "a tie with the control, structure not usable")
        self.assertEqual(self.choose(0.0, 0.0, 0.0), "LR3", "all three tie")
        self.assertEqual(self.choose(0.0, -5e-5, 5e-5), "LR3", "it beats only the control")
        self.assertEqual(self.choose(0.0, 0.0, 0.0, structure=True), "M5.2F", "all tie and its structure is usable")
        self.assertEqual(self.choose(0.0, 0.0, 0.0, thin=5e-5), "M5.2F", "all tie and it helps thin pairs")
        self.assertEqual(self.choose(-5e-5, 0.0, -5e-5, thin=5e-5, structure=True), "LR3", "a measured loss is never excused")

    def test_a_possible_loss_beyond_delta_rules_a_challenger_out(self):
        paired = {"M5.2F - LR3": {"value": 0.0, "low": -1.1e-4, "high": 1.1e-4}, "control - LR3": interval(0.0), "M5.2F - control": interval(0.0)}
        out = m5_t_eval.decide({"M5.2F": True, "control": True}, paired, interval(5e-5), True)
        self.assertEqual(out["selected"], "LR3")

    def test_a_failed_gate_rules_a_challenger_out(self):
        self.assertEqual(self.choose(2e-4, 5e-5, 1.5e-4, gates=(False, True)), "control")
        self.assertEqual(self.choose(2e-4, 0.0, 2e-4, gates=(False, True)), "LR3")

    def test_usable_structure_needs_enough_tables_and_the_correlation_over_them(self):
        ranks = [1] * 13 + [0] * 12
        self.assertTrue(m5_t_eval.usable_structure(ranks, {"pooled": 0.7, "median": 0.6}))
        self.assertFalse(m5_t_eval.usable_structure(ranks[1:], {"pooled": 0.75, "median": 0.75}))
        self.assertFalse(m5_t_eval.usable_structure(ranks, {"pooled": 0.69, "median": 0.8}))
        self.assertFalse(m5_t_eval.usable_structure(ranks, {"pooled": None, "median": None}))

    def test_gates_catch_a_miscalibrated_model(self):
        rng = np.random.default_rng(0)
        n = 60_000
        z = rng.normal(0, 0.5, n)
        y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
        player, thin = np.arange(10 * n).reshape(n, 10), rng.random(n) < 0.25
        sigmoid = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
        good = m5_t_eval.model_gates(sigmoid(z), y, player, thin, [], True)
        bad = m5_t_eval.model_gates(sigmoid(1.5 * z), y, player, thin, [], True)
        self.assertTrue(0.9 < good["all_games"]["slope"]["value"] < 1.1)
        self.assertFalse(bad["ok"]["calibration slope"])
        self.assertFalse(bad["ok"]["thin support"])
        self.assertFalse(m5_t_eval.model_gates(sigmoid(z), y, player, thin, ["edge"], True)["passed"], "a penalty at an edge")


class Gauge(unittest.TestCase):
    def test_shared_and_specific_still_add_up_in_the_engine_s_gauge(self):
        _, s, _ = shared()
        layout, cc = s.base.layout, s.base.column_counts
        rng = np.random.default_rng(3)
        th = np.zeros(layout.size)
        L = np.zeros((len(GROUPS), layout.champions, layout.champions))
        for g in range(len(GROUPS)):
            full = rng.normal(size=L[g].shape)
            L[g] = full - full.T if lowrank.is_lane(g) else full
        R = rng.normal(size=L.shape)
        R = np.stack([r - r.T if lowrank.is_lane(g) else r for g, r in enumerate(R)])
        for g in range(len(GROUPS)):
            th[layout.group_slice(g)] = lowrank.stored(L[g] + R[g], lowrank.is_lane(g)).ravel()
        fixed = logistic.gauge_fix(layout, th, cc)
        whole = np.stack([m5_t_eval.sp.table(layout, fixed, g) for g in range(len(GROUPS))])
        np.testing.assert_allclose(m5_t_eval.gauged(layout, L, cc) + m5_t_eval.gauged(layout, R, cc), whole, atol=1e-9)


class PlanFile(unittest.TestCase):
    def setUp(self):
        self.plan = m5_guard.load_plan(REPO / "scripts/q1_4/plans/t.json")

    def test_it_covers_every_stage_once_with_an_explicit_device(self):
        stages = {}
        for e in self.plan["experiments"][1:]:
            args = e["args"]
            self.assertNotIn("--smoke", args)
            self.assertNotIn("--allow-cpu-fallback", args)
            name = args[args.index("--stages") + 1]
            stages[name] = args[args.index("--device") + 1]
            self.assertEqual(args[args.index("--name") + 1], e["id"])
        self.assertEqual(sorted(stages), sorted(m5_d.T_STAGES))
        self.assertEqual({k for k, v in stages.items() if v == "cpu"}, {"t_evaluate", "t_residuals", "t_export"}, "every training stage runs on the GPU")

    def test_it_lists_the_code_and_data_and_has_its_own_ledger(self):
        d = m5_guard.load_plan(REPO / "scripts/q1_4/plans/d.json")
        self.assertTrue(set(m5.FILES) | set(m5_d.FILES) | set(m5_t.FILES) <= set(self.plan["code"]))
        self.assertTrue(set(d["data"]) <= set(self.plan["data"]))
        self.assertNotEqual(self.plan["ledger"], d["ledger"])
        self.assertTrue(d["draft"], "the comprehensive plan stays protected")
        self.assertTrue(all((REPO / f).exists() for f in self.plan["code"]))

    def test_nothing_expensive_runs_before_the_gates_and_the_choice_waits_for_its_inputs(self):
        for e in self.plan["experiments"][2:]:
            self.assertTrue({"t0_smoke", "t1_gates", "t2_penalty"} - {e["id"]} <= set(m5_guard.requires(self.plan, e["id"])) | {e["id"]}, e["id"])
        self.assertTrue({"t3_tune", "t4_control", "t5_halves"} <= set(m5_guard.requires(self.plan, "t6_evaluate")))
        self.assertIn("t6_evaluate", m5_guard.requires(self.plan, "t8_export"))


class EndToEnd(unittest.TestCase):
    """Every stage through m5.main on 8,000 synthetic games, then the stages that only read, again, in a new invocation."""

    TRAIN = "t_gates,t_penalty,t_tune,t_control,t_halves,t_evaluate,t_residuals,t_export,t_crosscheck"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.root, cls.out = tmp / "arrays", tmp / "out"
        sel, _, _ = p0_arrays(cls.root, 8_000, seed=47)
        data = q14.load(cls.root, sel)
        (tmp / "selection.json").write_text(json.dumps(sel))
        (tmp / "benchmark.json").write_text(json.dumps({"primary": {"families": {q14.SP: {"tau2": reference_tau2(data).tolist()}}}}))
        cls.patches = (mock.patch.object(q14, "SELECTION", tmp / "selection.json"), mock.patch.object(q14, "REFERENCE", tmp / "benchmark.json"),
                       mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "1"}))
        cls.sizes, passes = counting_passes()
        with passes, mock.patch.object(m5, "full_fold_lr3", side_effect=AssertionError("a smoke run read the full-fold LR3")):
            cls.code = cls.main(cls.TRAIN, "all")
        real, calls = q14.lbfgs, []
        with mock.patch.object(q14, "lbfgs", lambda *a, **k: calls.append(1) or real(*a, **k)):
            cls.code_again = cls.main("t_evaluate,t_residuals,t_export", "again")
        cls.refits = len(calls)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def main(cls, stages, name):
        with contextlib.ExitStack() as stack:
            for p in (*cls.patches, quiet()):
                stack.enter_context(p)
            try:
                m5.main(["--smoke", "--stages", stages, "--root", str(cls.root), "--out", str(cls.out), "--threads", "1", "--name", name, "--device", "cpu"])
            except SystemExit as e:
                return e.code

    def record(self, name="all"):
        return json.loads((self.out / "m5_smoke" / "t" / f"{name}.json").read_text(encoding="utf-8"))

    def test_it_completes_with_every_hard_check_passing(self):
        r = self.record()
        self.assertEqual([h["check"] for h in r["hard"] if not h["ok"]], [])
        self.assertEqual((self.code, self.code_again, r["skipped_stages"], r["checkpoint"]), (0, 0, [], "T"))

    def test_reading_stages_compute_no_fit_and_repeat_their_choice(self):
        self.assertEqual(self.refits, 0)
        a, b = self.record()["stages"], self.record("again")["stages"]
        self.assertEqual(a["t_evaluate"]["decision"], b["t_evaluate"]["decision"])
        self.assertEqual(a["t_export"]["versions"], b["t_export"]["versions"], "an identical artifact keeps its version")

    def test_no_pass_sees_more_than_the_smoke_cap(self):
        self.assertLessEqual(max(self.sizes), m5.SMOKE_GAMES)

    def test_the_half_folds_use_the_whole_fold_s_penalties(self):
        st = self.record()["stages"]
        fits = self.out / "m5_smoke" / "t" / "fits"
        full = json.loads(next((fits / "full").glob(f"{st['t_tune']['final']['key']}.json")).read_text())
        for side in "AB":
            half = json.loads(next((fits / f"full_{side}").glob(f"{st['t_halves']['halves'][side]['fit']['key']}.json")).read_text())
            self.assertEqual((half["spec"]["gamma"], half["spec"]["mu"]), (full["spec"]["gamma"], full["spec"]["mu"]))
            self.assertLess(half["games"], full["games"])

    def test_the_record_answers_the_brief_s_questions(self):
        st = self.record()["stages"]
        e = st["t_evaluate"]
        self.assertEqual(set(e["paired"]["calibrated"]), {"M5.2F - LR3", "control - LR3", "M5.2F - control"})
        parts = e["attribution"]
        self.assertAlmostEqual(parts["total"]["value"], parts["revised_regularization"]["value"] + parts["shared_structure"]["value"], places=12)
        self.assertIn(e["decision"]["selected"], ("LR3", "control", "M5.2F"))
        self.assertEqual(len(st["t_residuals"]["tables"]), 25)
        self.assertEqual(st["t_gates"]["equivalence"]["checks"][1]["ok"], True)
        self.assertEqual(st["t_crosscheck"]["fit"]["start"], "random1")

    def test_the_specific_part_s_value_covers_the_whole_fold_both_halves_and_every_band(self):
        v = self.record()["stages"]["t_residuals"]["specific_value"]
        e = self.record()["stages"]["t_evaluate"]["models"]
        whole = v["whole_against_shared_only"]
        self.assertAlmostEqual(whole["shared_only_log_loss"]["raw"] - whole["raw"]["value"], e["M5.2F"]["validation_log_loss"], places=9)
        self.assertEqual((set(v["halves"]), len(v["bands"])), ({"A", "B"}, 6))
        self.assertTrue(all(np.isfinite(b["specific_added"]["value"]) for b in v["bands"]))

    def test_the_exported_models_load_without_the_training_code(self):
        root = self.out / "m5_smoke" / "t" / "models"
        art = artifact.load_selected(root)
        model = value.PairwiseModel(art)
        self.assertLess(value.self_check(model, art.vectors), 1e-6)
        self.assertTrue(artifact.load_selected(root, "fallback").manifest["version"].startswith("lr3-"))
        self.assertEqual(len([p for p in root.iterdir() if p.is_dir()]), 3, "all three models are exported")

    def test_one_half_fold_is_in_memory_at_a_time(self):
        import gc
        cx = types.SimpleNamespace(scopes={})
        alive, seen = [], []

        class Half:
            pass

        def scope(*_):
            gc.collect()
            seen.append(sum(r() is not None for r in alive))
            h = Half()
            h.base = types.SimpleNamespace(pen=None, _replace=lambda **k: h.base)
            alive.append(weakref.ref(h))
            return h
        study = types.SimpleNamespace(sc=types.SimpleNamespace(name="full", s=types.SimpleNamespace(base=types.SimpleNamespace(column_counts=None))),
                                      select=lambda: None, release=lambda: None, compute=False)

        class HS:
            def __init__(self, cx, sc, gpu, compute):
                self.sc, self.touched = sc, {}
            with_mu = release = lambda self, *a: None
            spec = from_lr3 = lambda self, *a: None

            def final(self, *a):
                return 0, {}
        cx.gpu = False
        with mock.patch.object(m5_t, "penalty", lambda *a: {"mu_eb": [1.0], "rule": "linear"}), mock.patch.object(m5_t, "half_scope", scope), \
                mock.patch.object(m5_t, "HybridStudy", HS), mock.patch.object(m5_t_eval, "split", lambda *a: (0, 0)), \
                mock.patch.object(lowrank, "ranks", lambda *a: 0), mock.patch.object(lowrank, "theta", lambda *a: 0):
            m5_t_eval.half_splits(cx, {"study": study, "cfg": None})
        self.assertEqual(seen, [0, 0], "half A is gone when half B loads")


if __name__ == "__main__":
    unittest.main()
