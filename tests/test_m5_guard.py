"""Checkpoint C2.1's execution safeguards (scripts/q1_4/m5_guard.py, scripts/q1_4/m5_queue.py): plans and their
dependency rule, the persistent ledger and its gate across separate processes, duplicate prevention, stale locks,
the resource watchdog and the pause file, and the runner's exit codes. Nothing here fits a model or reads data."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.q1_4 import m5_guard as guard
from scripts.q1_4 import m5_queue, m5_torch

REPO = Path(__file__).resolve().parents[1]


def write_plan(folder: Path, experiments, name="t") -> Path:
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"name": name, "ledger": str(folder / "ledger" / name), "experiments": experiments}), encoding="utf-8")
    return path


def child(exp_id, code=0, crash=False, **extra):
    args = ["--exit", str(code)] + (["--crash"] if crash else [])
    return {"id": exp_id, "module": "tests.m5_queue_child", "args": args, **extra}


class Plans(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_experiment_requires_the_earlier_ones_unless_declared_independent_with_a_rationale(self):
        plan = guard.load_plan(write_plan(self.dir, [child("a"), child("b"), child("c", independent_of={"a": "reads no output of a"})]))
        self.assertEqual(guard.requires(plan, "a"), [])
        self.assertEqual(guard.requires(plan, "b"), ["a"])
        self.assertEqual(guard.requires(plan, "c"), ["b"])
        for bad in ([child("a"), child("a")], [child("a", independent_of={"b": "x"}), child("b")],
                    [child("a"), child("b", independent_of={"a": " "})]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                guard.load_plan(write_plan(self.dir, bad, name="bad"))

    def test_the_gate_holds_across_ledger_objects_and_reports_duplicates_and_stale_requirements(self):
        plan = guard.load_plan(write_plan(self.dir, [child("a"), child("b")]))
        fp = guard.fingerprint(plan, "b", "code1", [])
        g = guard.gate(guard.Ledger(Path(plan["ledger"])), plan, "b", fp)
        self.assertEqual((g.action, g.exit_code), ("blocked", guard.EXIT_BLOCKED))
        first = guard.Ledger(Path(plan["ledger"]))
        first.begin("a", guard.fingerprint(plan, "a", "code1", []), [])
        first.finish("a", "failed", guard.EXIT_FAILED, ["H-F certificate"])
        again = guard.Ledger(Path(plan["ledger"]))
        g = guard.gate(again, plan, "b", fp)
        self.assertEqual(g.action, "blocked", "a separate invocation sees the failure on disk")
        self.assertIn("failed", g.reason)
        self.assertIn("H-F certificate", g.reason)
        again.begin("a", guard.fingerprint(plan, "a", "code1", []), [])
        again.finish("a", "completed", 0)
        self.assertEqual(guard.gate(again, plan, "b", fp).action, "run")
        self.assertEqual(len(again.get("a")["history"]), 1, "the failed attempt is kept")
        self.assertEqual(guard.gate(again, plan, "b", guard.fingerprint(plan, "b", "code2", [])).action, "blocked",
                         "a requirement completed under other code is stale")
        again.begin("b", fp, [])
        again.finish("b", "completed", 0)
        g = guard.gate(again, plan, "b", fp)
        self.assertEqual((g.action, g.exit_code), ("done", guard.EXIT_OK), "a completed experiment is not run twice")
        self.assertEqual(guard.gate(again, plan, "b", fp, rerun=True).action, "run")

    def test_a_running_record_blocks_while_its_process_lives_and_becomes_interrupted_when_it_is_gone(self):
        plan = guard.load_plan(write_plan(self.dir, [child("a")]))
        ledger = guard.Ledger(Path(plan["ledger"]))
        fp = guard.fingerprint(plan, "a", "c", [])
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            ledger.put("a", {"id": "a", "state": "running", "pid": sleeper.pid, "fingerprint": fp, "history": []})
            self.assertEqual(guard.gate(ledger, plan, "a", fp).action, "blocked")
        finally:
            sleeper.kill()
            sleeper.wait()
        self.assertEqual(guard.gate(ledger, plan, "a", fp).action, "run")
        self.assertEqual(ledger.get("a")["state"], "interrupted")


class Watchdog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pause = Path(self.tmp.name) / "PAUSE"
        self.clock = [0.0]

    def tearDown(self):
        self.tmp.cleanup()

    def dog(self, policy=guard.CPU_POLICY, process=None, system=None, gpu=None, device=None):
        return guard.Watchdog(policy, self.pause, process=process or (lambda: {"private_mb": 500, "private_working_set_mb": 400}),
                              system=system or (lambda: {"available_mb": 8000}), gpu=gpu or (lambda: {"dedicated_mb": 900, "shared_mb": 0}),
                              device=device or (lambda: 9000), clock=lambda: self.clock[0])

    def test_pause_file_and_each_cap_interrupt(self):
        self.dog().poll()
        self.pause.write_text("")
        with self.assertRaises(guard.Interrupt) as e:
            self.dog().poll()
        self.assertIn("pause requested", str(e.exception))
        self.pause.unlink()
        cases = [(guard.CPU_POLICY, {"system": lambda: {"available_mb": 1500}}, "available physical memory"),
                 (guard.CPU_POLICY, {"process": lambda: {"private_mb": 1600, "private_working_set_mb": 400}}, "private commit"),
                 (guard.GPU_POLICY, {"process": lambda: {"private_mb": 3000, "private_working_set_mb": 2700}}, "private working set"),
                 (guard.GPU_POLICY, {"gpu": lambda: {"dedicated_mb": 900, "shared_mb": 600}}, "shared GPU memory"),
                 (guard.GPU_POLICY, {"device": lambda: 1000}, "free on the GPU")]
        for policy, sources, text in cases:
            with self.subTest(text=text), self.assertRaises(guard.Interrupt) as e:
                self.dog(policy, **sources).poll()
            self.assertIn(text, str(e.exception))
        self.dog(guard.GPU_POLICY, process=lambda: {"private_mb": 3900, "private_working_set_mb": 2000}).poll()

    def test_memory_is_sampled_at_most_every_poll_seconds_but_the_pause_file_every_call(self):
        level = {"available_mb": 8000}
        d = self.dog(system=lambda: dict(level))
        d.poll()
        level["available_mb"] = 100
        d.poll()
        self.clock[0] += guard.POLL_SECONDS
        with self.assertRaises(guard.Interrupt):
            d.poll()
        level["available_mb"] = 8000
        d2 = self.dog(system=lambda: dict(level))
        d2.poll()
        self.pause.write_text("")
        with self.assertRaises(guard.Interrupt):
            d2.poll()

    def test_preflight_refuses_with_exit_6(self):
        with self.assertRaises(guard.ResourceError) as e:
            guard.preflight(guard.GPU_POLICY, system=lambda: {"available_mb": 4000})
        self.assertEqual(e.exception.code, guard.EXIT_RESOURCES)
        guard.preflight(guard.CPU_POLICY, system=lambda: {"available_mb": 4000})

    @unittest.skipUnless(os.name == "nt", "Windows memory counters")
    def test_the_windows_counters_read(self):
        p, s = guard.process_memory(), guard.system_memory()
        self.assertGreater(p["private_mb"], 0)
        self.assertGreater(p["private_working_set_mb"], 0)
        self.assertGreater(s["available_mb"], 0)
        g = guard.gpu_process_memory()
        self.assertTrue(g is None or set(g) == {"dedicated_mb", "shared_mb"})


class Queue(unittest.TestCase):
    """The runner on stand-in experiments, each its own process."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = {**os.environ, "PYTHONPATH": str(REPO)}

    def tearDown(self):
        self.tmp.cleanup()

    def run_plan(self, path, **kw):
        with mock.patch("builtins.print"):
            return m5_queue.run(path, env=self.env, pause_file=self.dir / "PAUSE", **kw)

    def test_a_failure_blocks_its_dependents_but_not_declared_independent_experiments(self):
        path = write_plan(self.dir, [child("a"), child("b", code=1), child("c"), child("d", independent_of={"b": "x", "c": "y"})])
        self.assertEqual(self.run_plan(path), guard.EXIT_FAILED)
        ledger = guard.Ledger(self.dir / "ledger" / "t")
        self.assertEqual([(ledger.get(x) or {}).get("state") for x in "abcd"], ["completed", "failed", None, "completed"])
        summary = ledger.get("queue_summary")
        self.assertEqual([e.get("exit_code", e.get("action")) for e in summary["experiments"]], [0, 1, "blocked", 0])
        self.assertEqual(self.run_plan(path, only={"c"}), guard.EXIT_BLOCKED, "c launched alone is still refused")
        self.assertIsNone(ledger.get("c"))

    def test_rerun_skips_completed_experiments_and_exit_codes_propagate(self):
        path = write_plan(self.dir, [child("a"), child("b")])
        self.assertEqual(self.run_plan(path), 0)
        before = guard.Ledger(self.dir / "ledger" / "t").get("a")["finished_at"]
        self.assertEqual(self.run_plan(path), 0)
        self.assertEqual(guard.Ledger(self.dir / "ledger" / "t").get("a")["finished_at"], before, "not run again")
        crash = write_plan(self.dir, [child("a"), child("x", crash=True)], name="crash")
        self.assertEqual(self.run_plan(crash), guard.EXIT_CRASHED)
        rec = guard.Ledger(self.dir / "ledger" / "crash").get("x")
        self.assertEqual(rec["state"], "crashed")
        self.assertIn("planted crash", Path(rec["failure_log"]).read_text(encoding="utf-8"))
        stop = write_plan(self.dir, [child("a", code=4), child("b")], name="stop")
        self.assertEqual(self.run_plan(stop), guard.EXIT_INTERRUPTED)
        self.assertIsNone(guard.Ledger(self.dir / "ledger" / "stop").get("b"), "nothing starts after an interruption")

    def test_the_pause_file_stops_the_runner_before_it_starts(self):
        path = write_plan(self.dir, [child("a")])
        (self.dir / "PAUSE").write_text("")
        self.assertEqual(self.run_plan(path), guard.EXIT_INTERRUPTED)
        self.assertIsNone(guard.Ledger(self.dir / "ledger" / "t").get("a"))

    def test_worst_orders_exit_codes_by_severity(self):
        self.assertEqual(m5_queue.worst([0, 3, 1]), 1)
        self.assertEqual(m5_queue.worst([0, 5, 4]), 4)
        self.assertEqual(m5_queue.worst([0, 0]), 0)


class SummationBound(unittest.TestCase):
    """D-120's per-component bound on synthetic games: two orders of the same sum stay inside it, and a planted
    error far smaller than the old relative tolerance's blind spot does not."""

    def test_reordering_passes_and_planted_errors_fail(self):
        from src import logistic
        from src.logistic import MODELS, Layout, Problem
        LR3 = MODELS["LR3"]
        from tests.test_logistic import world
        layout = Layout(2, 12)
        champ, patch, offset, y = world(20_000, layout, 5)
        rng = np.random.default_rng(6)
        theta = rng.normal(0, 0.3, layout.size)
        pr = Problem(layout, LR3, champ, patch, offset, y, np.full(layout.size, 2.0))
        order = rng.permutation(len(y))
        shuffled = pr._replace(champ=champ[order], patch=patch[order], offset=offset[order], y=y[order])
        g_a, g_b = logistic.loss_grad(pr, theta)[1], logistic.loss_grad(shuffled, theta)[1]
        A, n = m5_torch.summation_scale(pr, theta)
        self.assertLessEqual(m5_torch.bound_ratio(g_b, g_a, A, n), 1.0)
        drop = pr._replace(champ=champ[1:], patch=patch[1:], offset=offset[1:], y=y[1:])
        self.assertGreater(m5_torch.bound_ratio(logistic.loss_grad(drop, theta)[1], g_a, A, n), 1.0, "one game missing")
        single = pr._replace(offset=offset.astype(np.float32).astype(np.float64))
        self.assertGreater(m5_torch.bound_ratio(logistic.loss_grad(single, theta)[1], g_a, A, n), 1.0, "offsets rounded to float32")


if __name__ == "__main__":
    unittest.main()
