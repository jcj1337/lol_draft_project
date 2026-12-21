"""scripts/q1_4/m5_report.py on the records of one synthetic smoke run of every checkpoint D stage (the run of
tests/test_m5.py's EndToEnd fixture: 8,000 synthetic games, --smoke). The report must render only record values, say
"Not available" for a missing stage, list failed hard checks first, and write a table behind every markdown table and
figure, with or without matplotlib."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_d, m5_report
from tests.test_logistic import p0_arrays
from tests.test_m5 import reference_tau2

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HEADINGS = ("Provenance", "The 500k pilot", "Full-scale tuning", "Seeds and HM6", "Residual penalty", "Model comparison",
            "Paired comparisons", "Calibrated comparisons", "Support strata and HM5", "Selection optimism",
            "Readouts and stage forecasts", "Training versus validation loss", "Parameter counts", "Compute",
            "M5.3 residual analysis", "Data efficiency")
FIGURES_WITH_SMOKE_DATA = ("rank_curve", "regularization", "model_comparison", "paired", "calibration", "probability_distribution",
                           "convergence", "runtime", "residual_distributions", "data_efficiency")


def quietly(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
        result = fn(*args)
    return result, out.getvalue()


def table(md: str, name: str) -> list[dict]:
    """The markdown table whose source line names tables/<name>.csv, as one dict per row keyed by header."""
    lines = md.splitlines()
    end = next(i for i, line in enumerate(lines) if f"Data: `tables/{name}.csv`" in line and line.startswith("Source:"))
    i = end - 2
    block = []
    while i >= 0 and lines[i].startswith("|"):
        block.insert(0, lines[i])
        i -= 1

    def cells(line):
        return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
    head = cells(block[0])
    return [dict(zip(head, cells(line))) for line in block[2:]]


def row(rows: list[dict], key: str, value: str) -> dict:
    return next(r for r in rows if r[key] == value)


def ci(e: dict, digits: int = 3, scale: float = 1e3) -> str:
    return f"{e['value'] * scale:.{digits}f} [{e['low'] * scale:.{digits}f}, {e['high'] * scale:.{digits}f}]"


class Report(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        arrays = tmp / "arrays"
        selection, _, _ = p0_arrays(arrays, 8_000, seed=41)
        data = q14.load(arrays, selection)
        (tmp / "selection.json").write_text(json.dumps(selection))
        (tmp / "benchmark.json").write_text(json.dumps({"primary": {"families": {q14.SP: {"tau2": reference_tau2(data).tolist()}}}}))
        cls.out = tmp / "out"
        argv = ["--smoke", "--stages", ",".join(m5_d.D_STAGES), "--root", str(arrays), "--out", str(cls.out), "--threads", "1",
                "--name", "dsmoke"]
        with mock.patch.object(q14, "SELECTION", tmp / "selection.json"), mock.patch.object(q14, "REFERENCE", tmp / "benchmark.json"), \
                mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "1"}), contextlib.redirect_stdout(io.StringIO()):
            try:
                m5.main(argv)
            except SystemExit as e:
                assert e.code == 0, f"the smoke pipeline exited {e.code}"
        cls.root = cls.out / "m5_smoke" / "d"
        cls.records = {s: json.loads((cls.root / "stages" / "dsmoke" / f"{s}.json").read_text(encoding="utf-8")) for s in m5_d.D_STAGES}
        cls.dest = tmp / "report"
        cls.code, cls.printed = quietly(m5_report.main, ["--out", str(cls.out), "--smoke", "--dest", str(cls.dest)])
        cls.md = (cls.dest / "report.md").read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy_out(self, name: str) -> Path:
        """A copy of the smoke run's records (stage folders and run record, no fits) to plant changes in."""
        out = Path(self.tmp.name) / name
        root = out / "m5_smoke" / "d"
        shutil.copytree(self.root / "stages", root / "stages")
        shutil.copy(self.root / "dsmoke.json", root / "dsmoke.json")
        return out

    def report(self, out: Path, dest_name: str, *extra: str, figures: bool = False) -> tuple[int, str, str]:
        dest = Path(self.tmp.name) / dest_name
        with contextlib.ExitStack() as stack:
            if not figures:
                stack.enter_context(mock.patch.object(m5_report, "pyplot", lambda: None))
            code, printed = quietly(m5_report.main, ["--out", str(out), "--smoke", "--dest", str(dest), *extra])
        return code, printed, (dest / "report.md").read_text(encoding="utf-8")

    def test_stage_list_matches_the_pipeline(self):
        self.assertEqual(m5_report.STAGES, m5_d.D_STAGES)

    def test_every_section_heading_in_order(self):
        self.assertEqual(self.code, 0)
        at = [self.md.index(f"\n## {h}\n") for h in HEADINGS]
        self.assertEqual(at, sorted(at), "sections out of order")

    def test_smoke_banner(self):
        self.assertIn("Smoke run: nothing here is a result.", self.md.split("## Provenance")[0])

    def test_rendered_cells_equal_record_values(self):
        ev, pilot = self.records["evaluate"], self.records["pilot"]
        m = row(table(self.md, "model_comparison"), "Model", "M5.1")
        self.assertEqual(m["Log loss (nats)"], f"{ev['models']['M5.1']['validation_log_loss']:.6f}")
        self.assertEqual(m["Δ (10⁻³ nats) [95% CI]"], ci(ev["models"]["M5.1"]["delta"]))
        self.assertEqual(m["AUC"], f"{ev['models']['M5.1']['auc']:.4f}")
        self.assertEqual(m["F_0.60"], f"{ev['models']['M5.1']['spread']['f_t']['0.6']:.3f}")
        self.assertEqual(m["Slope [95% CI]"], ci(ev["models"]["M5.1"]["calibration"]["slope"], scale=1.0))
        p = row(table(self.md, "paired"), "Comparison A - B", "M5.2F - M5.1")
        self.assertEqual(p["B − A log loss (10⁻³ nats) [95% CI]"], ci(ev["paired"]["M5.2F - M5.1"]))
        sweep = {c["k"]: c for c in self.records["m51_sweep"]["curve"]}
        r = next(x for x in table(self.md, "rank_curve") if x["Scope"] == "full" and x["k"] == "8")
        self.assertEqual(r["Validation log loss (nats)"], f"{sweep[8]['validation']:.8f}")
        mu = row(table(self.md, "residual_penalty"), "Group", "top lane")
        self.assertEqual(mu["μ^EB adopted"], f"{self.records['residual_diagnostic']['mu_eb'][0]:.6g}")
        s = row(table(self.md, "seeds_M51"), "Start", "spectral")
        self.assertEqual(s["Validation log loss (nats)"], f"{self.records['m51_seeds']['runs']['spectral']['validation']:.10f}")
        d = row(table(self.md, "data_efficiency"), "Comparison", "M5.1 - LR3")
        self.assertEqual(d["500k pilot (10⁻³ nats) [95% CI]"], ci(pilot["evaluate"]["paired"]["M5.1 - LR3"]))
        self.assertEqual(d["Full scale (10⁻³ nats) [95% CI]"], ci(ev["paired"]["M5.1 - LR3"]))
        o = row(table(self.md, "optimism"), "Family", "M5.1")
        self.assertEqual(o["Cost, half A (10⁻³ nats)"], f"{ev['optimism']['M5.1']['cost_of_half_selection']['A'] * 1e3:.4f}")
        t = row(table(self.md, "training_validation"), "Model", "LR3")
        self.assertEqual(t["Training log loss (nats)"], f"{ev['training_log_loss']['LR3']:.6f}")

    def test_null_and_missing_values_render_as_words(self):
        rep = table(self.md, "replication")
        self.assertTrue(all(r["Average slope"] == "n/a" for r in rep), "the smoke run has no cell with 1,000 games, so slopes are null")
        top = table(self.md, "strata_top_lane_count")
        empty = row(top, "Bin", "0")
        self.assertEqual(empty["Validation games"], "0")
        self.assertEqual(empty["M5.1 - LR3 (10⁻³ nats) [CI]"], "n/a", "an empty bin's comparison is stored as null")
        hm5 = self.md.split("### HM5 (exploratory)", 1)[1].split("\n## ", 1)[0]
        self.assertIn(f"Verdict: {self.records['evaluate']['strata']['hm5']['verdict']}.", hm5)

    def test_tables_behind_every_markdown_table_and_figure(self):
        named = set(re.findall(r"Data: `tables/([\w]+)\.csv`", self.md))
        self.assertGreater(len(named), 30)
        for name in named:
            self.assertTrue((self.dest / "tables" / f"{name}.csv").is_file(), name)
            j = json.loads((self.dest / "tables" / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(j["name"], name)
        paired = json.loads((self.dest / "tables" / "paired.json").read_text(encoding="utf-8"))
        entry = next(r for r in paired["rows"] if r["comparison"] == "M5.2F - M5.1")
        self.assertEqual(entry["estimate"], self.records["evaluate"]["paired"]["M5.2F - M5.1"], "the JSON table keeps full precision")

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_figures_written_with_captions(self):
        for name in FIGURES_WITH_SMOKE_DATA:
            self.assertTrue((self.dest / "figures" / f"{name}.png").is_file(), name)
            self.assertIn(f"](figures/{name}.png)", self.md)
        for png in (self.dest / "figures").glob("*.png"):
            caption = self.md.split(f"](figures/{png.name})", 1)[1].split("\n\n", 2)[1]
            self.assertTrue(caption.startswith("*Figure:") and "Data: `tables/" in caption, png.name)

    def test_without_matplotlib_the_report_and_tables_are_written(self):
        dest = Path(self.tmp.name) / "no_matplotlib"
        with mock.patch.dict(sys.modules, {"matplotlib": None, "matplotlib.pyplot": None}):
            code, printed = quietly(m5_report.main, ["--out", str(self.out), "--smoke", "--dest", str(dest)])
        self.assertEqual(code, 0)
        md = (dest / "report.md").read_text(encoding="utf-8")
        self.assertFalse(list(dest.glob("figures/*.png")))
        self.assertEqual(md.count("Not rendered: matplotlib is not installed."), len(FIGURES_WITH_SMOKE_DATA) + 1)
        captions = re.findall(r"\*Figure: .*?Data: `tables/(\w+)\.csv`\.\*", md)
        self.assertEqual(len(captions), len(FIGURES_WITH_SMOKE_DATA) + 1)
        for name in captions:
            self.assertTrue((dest / "tables" / f"{name}.csv").is_file(), name)
        self.assertIn("figures rendered: none", printed)

    def test_failed_hard_check_listed_first(self):
        out = self.copy_out("planted_failure")
        path = out / "m5_smoke" / "d" / "stages" / "dsmoke" / "evaluate.json"
        r = json.loads(path.read_text(encoding="utf-8"))
        r["hard"].append({"check": "planted check that failed", "value": 1.0, "expected": "at most 0", "ok": False})
        path.write_text(json.dumps(r), encoding="utf-8")
        code, _, md = self.report(out, "planted_failure_report")
        self.assertEqual(code, 0)
        failed = md.index("### Failed hard checks")
        self.assertLess(failed, md.index("### Records"))
        self.assertLess(failed, md.index("## The 500k pilot"))
        self.assertIn("planted check that failed", md[failed:md.index("### Records")])
        self.assertNotIn("### Failed hard checks", self.md)

    def test_missing_stage_is_not_available_and_exits_zero(self):
        out = self.copy_out("missing_m53")
        (out / "m5_smoke" / "d" / "stages" / "dsmoke" / "m53.json").unlink()
        code, printed, md = self.report(out, "missing_m53_report")
        self.assertEqual(code, 0)
        section = md.split("## M5.3 residual analysis", 1)[1].split("\n## ", 1)[0]
        self.assertIn("Not available: m5.3 residual analysis. No m53 stage record under", section)
        self.assertEqual(row(table(md, "records"), "Stage", "m53")["Record name"], "not available")
        self.assertIn("stages without a record: m53", printed)
        self.assertIn("Data: `tables/data_efficiency.csv`", md, "the other sections still render")

    def test_newest_record_wins_unless_names_are_given(self):
        out = self.copy_out("two_names")
        stages = out / "m5_smoke" / "d" / "stages"
        older = json.loads((stages / "dsmoke" / "evaluate.json").read_text(encoding="utf-8"))
        older["finished_at"] = "2000-01-01T00:00:00"
        older["paired"]["M5.2F - M5.1"] = {"value": 0.00123, "se": 0.0001, "low": 0.00103, "high": 0.00143}
        (stages / "older").mkdir()
        (stages / "older" / "evaluate.json").write_text(json.dumps(older), encoding="utf-8")
        newest = ci(self.records["evaluate"]["paired"]["M5.2F - M5.1"])
        _, _, md = self.report(out, "two_names_default")
        self.assertEqual(row(table(md, "paired"), "Comparison A - B", "M5.2F - M5.1")["B − A log loss (10⁻³ nats) [95% CI]"], newest)
        _, _, md = self.report(out, "two_names_older", "--names", "older")
        self.assertEqual(row(table(md, "paired"), "Comparison A - B", "M5.2F - M5.1")["B − A log loss (10⁻³ nats) [95% CI]"],
                         "1.230 [1.030, 1.430]")
        self.assertIn("Not available: the 500k pilot. No pilot stage record", md)

    def test_examples_and_agreement_from_planted_m53_values(self):
        out = self.copy_out("planted_m53")
        path = out / "m5_smoke" / "d" / "stages" / "dsmoke" / "m53.json"
        r = json.loads(path.read_text(encoding="utf-8"))
        defs = {d: {"value": 0.01 * (i + 1), "se": 0.004, "z": 2.5 * (i + 1) - 6.0, "rank": i + 1, "in_top": True, "half_a": 0.01,
                    "half_a_same_sign": True, "half_b": -0.002, "half_b_same_sign": False} for i, d in enumerate(m5_report.DEFINITIONS)}
        r["by_min_games"]["1000"]["examples"] = [{"label": "Malphite vs Sylas (top lane)", "g": 0, "x": 3, "y": 7, "row": "a", "col": "b",
                                                  "games": 4321, "flipped": False, "qualifies": True, "defs": defs}]
        r["by_min_games"]["1000"]["agreement"]["R-HC|R-HF"]["median_corr_z"] = 0.83
        path.write_text(json.dumps(r), encoding="utf-8")
        code, _, md = self.report(out, "planted_m53_report", figures=HAS_MATPLOTLIB)
        self.assertEqual(code, 0)
        ex = row(table(md, "examples"), "Example", "Malphite vs Sylas (top lane)")
        self.assertEqual(ex["Training games"], "4,321")
        self.assertEqual(ex["R-svd z (half signs)"], "-3.50 (A same, B opposite)")
        self.assertEqual(ex["R-HF z (half signs)"], "6.50 (A same, B opposite)")
        agree = next(x for x in table(md, "residual_agreement") if x["Min games"] == "1000" and x["Definitions"] == "R-HC vs R-HF")
        self.assertEqual(agree["Median z correlation"], "0.830")
        if HAS_MATPLOTLIB:
            figures = Path(self.tmp.name) / "planted_m53_report" / "figures"
            self.assertTrue((figures / "examples.png").is_file())
            self.assertTrue((figures / "residual_agreement.png").is_file())


if __name__ == "__main__":
    unittest.main()
