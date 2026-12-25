"""M6 checkpoint D (docs/research/Q1.4_M6.md §D3 and §D6): the configurations and their seeds, the plans' code lists, Holm's
adjustment, the curve fit, the selection rule of §D3.6, and memory-mapped averages of members."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_4 import m6b, m6c, m6d, m6d_eval, m6d_export, m6d_interim
from src.transformer import Spec

REPO = Path(__file__).resolve().parents[1]


class Configurations(unittest.TestCase):
    def test_no_two_members_share_a_seed_or_a_name(self):
        seeds = [s for _, ss in m6d.CONFIGS.values() for s in ss]
        names = [m6d.fit_name(k, s) for k, (_, ss) in m6d.CONFIGS.items() for s in ss]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(seeds), 70)

    def test_m6p_keeps_checkpoint_c_s_configuration_and_names_for_the_reused_seeds(self):
        config, seeds = m6d.CONFIGS["P"]
        self.assertEqual(config, m6c.CONFIG)
        self.assertEqual(seeds, tuple(range(1, 51)))
        self.assertTrue(set(m6d.REUSED) <= set(seeds))
        for s in m6d.REUSED:
            self.assertEqual(m6d.fit_name("P", s), m6c.fit_name(s))

    def test_each_diversity_configuration_changes_only_width_or_decay(self):
        base = m6c.CONFIG._asdict()
        for k in m6d_eval.DIVERSE:
            changed = {f for f, v in m6d.CONFIGS[k][0]._asdict().items() if v != base[f]}
            self.assertTrue(changed in ({"spec"}, {"decay"}), (k, changed))
            self.assertEqual(m6d.CONFIGS[k][0].network().mixer, "pairs")

    def test_widths_keep_the_ffn_at_twice_the_width(self):
        for k in ("P32", "P128"):
            spec: Spec = m6d.CONFIGS[k][0].network()
            self.assertEqual(spec.ffn, 2 * spec.dim)

    def test_smoke_runs_take_the_first_seeds(self):
        self.assertEqual(m6d.seeds("W1", smoke=True), (301, 302))

    def test_the_plans_list_every_file_their_stages_read(self):
        train = json.loads((REPO / "scripts/q1_4/plans/m6d.json").read_text(encoding="utf-8"))
        ev = json.loads((REPO / "scripts/q1_4/plans/m6d_eval.json").read_text(encoding="utf-8"))
        self.assertTrue(set(m6d.files("fits")) <= set(train["code"]))
        self.assertTrue(set(m6d.files("evaluate")) <= set(ev["code"]))
        self.assertIn("scripts/q1_4/m6d_export.py", m6d.files("export"))

    def test_the_export_plan_lists_the_export_stage_s_files_and_reads_the_evaluation(self):
        plan = json.loads((REPO / "scripts/q1_4/plans/m6d_export.json").read_text(encoding="utf-8"))
        self.assertTrue(set(m6d.files("export")) <= set(plan["code"]))
        self.assertIn("outputs/q1_4/m6/d/evaluate.json", plan["data"])

    def test_the_interim_reading_lists_its_code_and_never_reads_the_fits_stage_record(self):
        plan = json.loads((REPO / "scripts/q1_4/plans/m6d_interim.json").read_text(encoding="utf-8"))
        self.assertTrue(set(m6d_interim.CODE) <= set(plan["code"]))
        self.assertNotIn("outputs/q1_4/m6/d/fits.json", plan["data"])
        self.assertNotEqual(plan["ledger"], json.loads((REPO / "scripts/q1_4/plans/m6d_eval.json").read_text(encoding="utf-8"))["ledger"])

    def test_the_interim_reading_takes_checkpoint_c_s_seeds_and_full_five_seed_configurations(self):
        self.assertEqual(m6d_interim.READ["P"], m6d.REUSED)
        for k, seeds in m6d_interim.READ.items():
            self.assertTrue(set(seeds) <= set(m6d.CONFIGS[k][1]))
            if k != "P":
                self.assertEqual(len(seeds), m6d_eval.MATCHED)
        self.assertNotIn("P128", m6d_interim.READ)


class Rules(unittest.TestCase):
    def test_holm_steps_down_and_stays_monotone(self):
        r = m6d_eval.holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(r["a"]["adjusted"], 0.03)
        self.assertAlmostEqual(r["c"]["adjusted"], 0.06)
        self.assertAlmostEqual(r["b"]["adjusted"], 0.06)
        self.assertEqual([k for k, v in r.items() if v["rejected"]], ["a"])

    def test_one_sided_p_matches_the_normal_tail(self):
        self.assertAlmostEqual(m6d_eval.one_sided_p({"value": 1.959964, "se": 1.0}), 0.025, places=6)
        self.assertGreater(m6d_eval.one_sided_p({"value": -1.0, "se": 1.0}), 0.5)

    def test_the_curve_fit_recovers_g_inf_and_b(self):
        g = {n: 0.6e-3 - 0.2e-3 / n for n in (1, 2, 3, 5, 10, 50)}
        fit = m6d_eval.fit_curve(g)
        self.assertAlmostEqual(fit["g_inf"], 0.6e-3, places=12)
        self.assertAlmostEqual(fit["b"], 0.2e-3, places=12)
        self.assertLess(fit["residual_rms"], 1e-15)

    def test_selection_prefers_fewer_fits_within_the_simplicity_margin(self):
        def row(v, q=True):
            return {"improvement": {"value": v}, "qualifies": q}
        rows = {"K1": row(0.030e-3), "K3": row(0.033e-3), "K4": row(0.050e-3, q=False)}
        self.assertEqual(m6d_eval.select(rows, {"K1": 50, "K3": 70, "K4": 70}, {"K1": 2, "K3": 2, "K4": 6}), "K1")
        rows["K3"] = row(0.040e-3)
        self.assertEqual(m6d_eval.select(rows, {"K1": 50, "K3": 70, "K4": 70}, {"K1": 2, "K3": 2, "K4": 6}), "K3")

    def test_nothing_is_selected_when_nothing_qualifies(self):
        rows = {"K1": {"improvement": {"value": 1.0}, "qualifies": False}}
        self.assertIsNone(m6d_eval.select(rows, {"K1": 1}, {"K1": 1}))


class ExportGroups(unittest.TestCase):
    ev = {"fits": {"P32": ["a1", "a2"], "W1": ["b1"], "W03": ["c1"], "P128": ["d1"], "P": ["p1", "p2", "p3"]},
          "heterogeneous": {"sets": {"Mix25": [["P", 0], ["P32", 1], ["P128", 0]], "P25": [["P", 0], ["P", 1]]}}}

    def test_the_stack_has_one_group_per_configuration_in_the_order_of_its_weights(self):
        g = m6d_export.groups(self.ev, "K4")
        self.assertEqual(list(g), ["P", *m6d_eval.DIVERSE])
        self.assertEqual(g["P"], ["p1", "p2", "p3"])

    def test_single_average_candidates_have_one_group_of_their_members(self):
        self.assertEqual(m6d_export.groups(self.ev, "K1"), {"P": ["p1", "p2", "p3"]})
        self.assertEqual(m6d_export.groups(self.ev, "K2"), {"Mix25": ["p1", "a2", "d1"]})
        self.assertEqual(sorted(m6d_export.groups(self.ev, "K3")["all"]), sorted(n for v in self.ev["fits"].values() for n in v))


class Members(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        (self.out / "fits").mkdir()
        rng = np.random.default_rng(3)
        self.effects = {"A": [rng.normal(size=11).astype(np.float32) for _ in range(3)], "B": [rng.normal(size=11).astype(np.float32) for _ in range(2)]}
        self.names = {k: [f"final: {k} {i}" for i in range(len(v))] for k, v in self.effects.items()}
        for k, v in self.effects.items():
            for name, e in zip(self.names[k], v):
                np.save(self.out / "fits" / f"{m6b.slug(name)}.f.npy", e)

    def tearDown(self):
        self.tmp.cleanup()

    def test_average_is_the_equal_weight_mean_of_the_members(self):
        m = m6d_eval.Members(self.out, self.names)
        picks = [("A", 0), ("A", 2), ("B", 1)]
        expected = np.mean([self.effects[k][i].astype(np.float64) for k, i in picks], axis=0)
        np.testing.assert_allclose(m.average(picks), expected, rtol=0, atol=1e-12)

    def test_spread_is_the_rms_distance_of_members_from_their_mean(self):
        m = m6d_eval.Members(self.out, self.names)
        picks = [("A", 1), ("B", 0)]
        centre = m.average(picks)
        expected = math.sqrt(np.mean([np.mean((self.effects[k][i] - centre) ** 2) for k, i in picks]))
        self.assertAlmostEqual(m.spread(picks, centre), expected, places=12)


if __name__ == "__main__":
    unittest.main()
