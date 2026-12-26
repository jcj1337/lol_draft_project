"""M6 checkpoint E (docs/research/Q1.4_M6.md §E3 and §E4): the four models' components, the rules, the forecast changes, the plan,
and the scoring and report on synthetic effects."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_3.splits import check
from scripts.q1_4 import m5_guard, m6, m6c_eval, m6d_eval, m6e

REPO = Path(__file__).resolve().parents[1]
KNOWN = ("E", "P50", "P20", *m6d_eval.DIVERSE, "S3")


def sig(z: float) -> float:
    return 1 / (1 + math.exp(-z))


class Models(unittest.TestCase):
    def test_k4_is_checkpoint_d_s_selection_in_its_weight_order(self):
        self.assertEqual(m6e.MODELS["K4"], ("E", "P50", *m6d_eval.DIVERSE))

    def test_the_transformer_models_add_s3_to_their_parent(self):
        self.assertEqual(m6e.MODELS["K4T"], (*m6e.MODELS["K4"], "S3"))
        self.assertEqual(m6e.MODELS["CT"], (*m6e.MODELS["C"], "S3"))

    def test_every_model_names_the_engine_once_and_only_known_components(self):
        for m, names in m6e.MODELS.items():
            self.assertEqual(names.count("E"), 1, m)
            self.assertLessEqual(set(names), set(KNOWN), m)
            self.assertEqual(len(names), len(set(names)), m)

    def test_contrasts_tests_and_changes_name_defined_models(self):
        for a, b in (*m6e.CONTRASTS.values(), *m6e.CHANGES.values()):
            self.assertIn(a, m6e.MODELS)
            self.assertIn(b, m6e.MODELS)
        self.assertLessEqual(set(m6e.RECORDED), set(m6e.MODELS))
        self.assertLessEqual(set(m6e.TESTED), set(m6e.CONTRASTS))
        self.assertEqual(m6e.CONTRASTS["attention adds to K4"], ("K4", "K4T"))
        self.assertEqual(m6e.CONTRASTS["K4T over CT"], ("CT", "K4T"))


class Rules(unittest.TestCase):
    @staticmethod
    def row(low: float = 0.0, halves=(1e-5, 2e-5)) -> dict:
        return {"log_loss": {"low": low}, "halves": list(halves)}

    def test_k4t_becomes_the_benchmark_only_when_holm_rejects_and_both_halves_improve(self):
        yes, no = {"rejected": True}, {"rejected": False}
        self.assertEqual(m6e.benchmark(self.row(), yes), "K4T")
        self.assertEqual(m6e.benchmark(self.row(), no), "CT")
        self.assertEqual(m6e.benchmark(self.row(halves=(1e-5, 0.0)), yes), "CT")
        self.assertEqual(m6e.benchmark(self.row(halves=(-1e-6, 2e-5)), yes), "CT")

    def test_retention_follows_holm_and_priority_needs_the_lower_bound_at_delta(self):
        self.assertEqual(m6e.retained(self.row(m6c_eval.DELTA), {"rejected": True}), {"retained": True, "priority": True})
        self.assertEqual(m6e.retained(self.row(m6c_eval.DELTA - 1e-9), {"rejected": True}), {"retained": True, "priority": False})
        self.assertEqual(m6e.retained(self.row(0.0), {"rejected": False}), {"retained": False, "priority": False})


class Changes(unittest.TestCase):
    def test_flips_accuracy_on_flips_and_probability_moves(self):
        za, zb = np.array([1.0, -1.0, 0.5, -0.5]), np.array([-1.0, -1.0, 0.5, 0.5])
        r = m6e.changes(za, zb, np.array([1, 1, 1, 1]), np.array([True, False, False, False]))
        self.assertEqual(r["flipped_games"], 2)
        self.assertAlmostEqual(r["flips"], 0.5)
        self.assertAlmostEqual(r["flips_thin"], 1.0)
        self.assertAlmostEqual(r["b_correct_on_flipped"], 0.5)
        big, small = 100 * (sig(1) - sig(-1)), 100 * (sig(0.5) - sig(-0.5))
        dp = r["abs_dp_pp"]
        self.assertAlmostEqual(dp["mean"], (big + small) / 4, places=12)
        self.assertAlmostEqual(dp["median"], small / 2, places=12)
        self.assertAlmostEqual(dp["max"], big, places=12)
        self.assertEqual((dp["share_above_1"], dp["share_above_5"]), (0.5, 0.5))
        self.assertAlmostEqual(r["rms_logodds"], math.sqrt(5 / 4), places=12)

    def test_identical_forecasts_change_nothing_and_leave_flipped_accuracy_undefined(self):
        z = np.array([0.3, -0.2, 0.1, -0.4])
        r = m6e.changes(z, z.copy(), np.array([1, 0, 0, 1]), np.array([True, True, False, False]))
        self.assertEqual((r["flips"], r["flips_thin"], r["flipped_games"]), (0.0, 0.0, 0))
        self.assertIsNone(r["b_correct_on_flipped"])
        self.assertEqual(r["abs_dp_pp"]["max"], 0.0)
        self.assertAlmostEqual(r["corr_logodds"], 1.0, places=12)


class Plan(unittest.TestCase):
    def test_the_plan_lists_the_code_the_records_it_reads_and_its_own_ledger(self):
        plan = m5_guard.load_plan(REPO / "scripts/q1_4/plans/m6e.json")
        self.assertLessEqual(set(m6e.CODE), set(plan["code"]))
        for p in ("outputs/q1_4/m6/d/evaluate.json", "outputs/q1_4/m6/c/evaluate.json", "outputs/q1_4/m6/d/fits.json", "outputs/q1_4/m6/b/networks.json",
                  *(path.as_posix() for path, _ in m6e.RECORDED.values())):
            self.assertIn(p, plan["data"])
        self.assertEqual([e["module"] for e in plan["experiments"]], ["scripts.q1_4.m6e"])
        others = [json.loads(p.read_text(encoding="utf-8"))["ledger"] for p in (REPO / "scripts/q1_4/plans").glob("*.json") if p.name != "m6e.json"]
        self.assertNotIn(plan["ledger"], others)


class Scoring(unittest.TestCase):
    """The scoring and the report end to end, on synthetic effects that share one signal."""

    @classmethod
    def setUpClass(cls):
        rng, n = np.random.default_rng(7), 4000
        signal = rng.normal(0, 0.5, n)
        y = (rng.random(n) < 1 / (1 + np.exp(-signal))).astype(np.int8)
        comp = {c: signal + rng.normal(0, 0.4, n) for c in KNOWN}
        fits = {"E": 0, "P50": 50, "P20": 20, "S3": 3} | {k: 5 for k in m6d_eval.DIVERSE}
        cls.r = m6e.score(comp, fits, np.zeros(n), y, rng.integers(0, 300, (n, 10)), rng.random(n) < 0.25)

    def test_each_contrast_is_the_paired_difference_of_its_models_scores(self):
        m = self.r["models"]
        for k, (a, b) in m6e.CONTRASTS.items():
            c = self.r["contrasts"][k]
            self.assertAlmostEqual(c["log_loss"]["value"], m[a]["log_loss"] - m[b]["log_loss"], places=12)
            self.assertAlmostEqual(c["brier"]["value"], m[a]["brier"] - m[b]["brier"], places=12)
            self.assertAlmostEqual(c["accuracy"]["value"], m[b]["accuracy"] - m[a]["accuracy"], places=12)

    def test_models_count_their_fits_and_weigh_each_component(self):
        m = self.r["models"]
        self.assertEqual({k: v["fits"] for k, v in m.items()}, {"C": 20, "K4": 70, "CT": 23, "K4T": 73})
        for k, v in m.items():
            self.assertEqual(list(v["weights_whole_fold"]), list(m6e.MODELS[k]))

    def test_the_share_absorbed_compares_attention_s_two_additions(self):
        c = self.r["contrasts"]
        expected = 1 - c["attention adds to K4"]["log_loss"]["value"] / c["attention adds to C"]["log_loss"]["value"]
        self.assertAlmostEqual(self.r["rules"]["E3.3 absorption"]["share absorbed"], expected, places=9)

    def test_the_record_is_json_and_the_report_renders_from_it(self):
        record = json.loads(json.dumps(self.r | {"hard": [check("a check", 0.0, "at most 1e-9", ok=True)]}, default=m6.plain))
        text = m6e.render(record)
        for name in (*m6e.MODELS, *m6e.CONTRASTS, *m6e.CHANGES, "a check"):
            self.assertIn(name, text)
        self.assertIn("No test-fold outcome was read", text)
        blocks, current = [], []
        for line in [*text.splitlines(), ""]:
            if line.startswith("|"):
                current.append(line.count("|"))
            elif current:
                blocks.append(current)
                current = []
        self.assertEqual(len(blocks), 6)
        for cells in blocks:
            self.assertEqual(set(cells), {cells[0]}, "every row of a table has its header's cells")


if __name__ == "__main__":
    unittest.main()
