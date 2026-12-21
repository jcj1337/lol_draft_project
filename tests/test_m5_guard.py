"""Checkpoint C2.1's execution safeguards (scripts/q1_4/m5_guard.py, scripts/q1_4/m5_queue.py): plans and their
dependency rule, transitive fingerprints and stale results, the persistent ledger and its gate across separate
processes, duplicate prevention, stale locks, the resource watchdog and the pause file, the runner's exit codes, its
status, pause, resume and GPU checks. Nothing here fits a model, reads data or touches the GPU."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.q1_4 import m5_guard as guard
from scripts.q1_4 import m5_queue, m5_torch

REPO = Path(__file__).resolve().parents[1]


def write_plan(folder: Path, experiments, name="t", **top) -> Path:
    path = folder / f"{name}.json"
    plan = {"name": name, "ledger": str(folder / "ledger" / name), "experiments": experiments, **top}
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def child(exp_id, code=0, crash=False, args=(), **extra):
    return {"id": exp_id, "module": "tests.m5_queue_child",
            "args": ["--exit", str(code)] + (["--crash"] if crash else []) + list(args), **extra}


def complete(plan: dict, *ids) -> guard.Ledger:
    """Records ids as completed under the plan's current fingerprints, as their runs would."""
    ledger, fps = guard.Ledger(Path(plan["ledger"])), guard.plan_fingerprints(plan)
    for x in ids:
        ledger.begin(x, fps[x], [])
        ledger.finish(x, "completed", guard.EXIT_OK)
    return ledger


def capture(fn, *args, **kw) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        try:
            code = fn(*args, **kw)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


def snapshot(folder: Path) -> dict:
    return {str(p): p.read_bytes() for p in folder.rglob("*") if p.is_file()} if folder.exists() else {}


class TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class Plans(TempDir):
    def test_every_experiment_requires_the_earlier_ones_unless_declared_independent_with_a_rationale(self):
        plan = guard.load_plan(write_plan(self.dir, [child("a"), child("b"), child("c", independent_of={"a": "reads no output of a"})]))
        self.assertEqual(guard.requires(plan, "a"), [])
        self.assertEqual(guard.requires(plan, "b"), ["a"])
        self.assertEqual(guard.requires(plan, "c"), ["b"])
        for bad, top in (([child("a"), child("a")], {}), ([child("a", independent_of={"b": "x"}), child("b")], {}),
                         ([child("a"), child("b", independent_of={"a": " "})], {}), ([child("a", estimate_hours=-1)], {}),
                         ([child("a", estimate_hours="2")], {}), ([child("a", purpose=3)], {}), ([child("a")], {"code": "m5.py"}),
                         ([child("a")], {"data": [1]})):
            with self.subTest(bad=bad, top=top), self.assertRaises(ValueError):
                guard.load_plan(write_plan(self.dir, bad, name="bad", **top))

    def test_the_gate_holds_across_ledger_objects_and_reports_duplicates_and_stale_requirements(self):
        plan = guard.load_plan(write_plan(self.dir, [child("a"), child("b")]))
        fps = guard.plan_fingerprints(plan)
        g = guard.gate(guard.Ledger(Path(plan["ledger"])), plan, "b", fps)
        self.assertEqual((g.action, g.exit_code), ("blocked", guard.EXIT_BLOCKED))
        first = guard.Ledger(Path(plan["ledger"]))
        first.begin("a", fps["a"], [])
        first.finish("a", "failed", guard.EXIT_FAILED, ["H-F certificate"])
        again = guard.Ledger(Path(plan["ledger"]))
        g = guard.gate(again, plan, "b", fps)
        self.assertEqual(g.action, "blocked", "a separate invocation sees the failure on disk")
        self.assertIn("failed", g.reason)
        self.assertIn("H-F certificate", g.reason)
        again.begin("a", fps["a"], [])
        again.finish("a", "completed", 0)
        self.assertEqual(guard.gate(again, plan, "b", fps).action, "run")
        self.assertEqual(len(again.get("a")["history"]), 1, "the failed attempt is kept")
        old = {"plan": "t", "entry_sha256": fps["a"]["entry_sha256"], "code_sha256": "c", "data": {}}
        again.put("a", {**again.get("a"), "fingerprint": old})
        g = guard.gate(again, plan, "b", fps)
        self.assertEqual(g.action, "blocked")
        self.assertIn("recorded under an older fingerprint format", g.reason)
        complete(plan, "a", "b")
        g = guard.gate(again, plan, "b", fps)
        self.assertEqual((g.action, g.exit_code), ("done", guard.EXIT_OK), "a completed experiment is not run twice")
        self.assertEqual(guard.gate(again, plan, "b", fps, rerun=True).action, "run")

    def test_a_smaller_plan_that_repeats_entries_on_the_same_ledger_shares_their_fingerprints(self):
        ledger = str(self.dir / "shared")
        full = guard.load_plan(write_plan(self.dir, [child("a"), child("b"), child("c")], name="full", ledger=ledger))
        part = guard.load_plan(write_plan(self.dir, [child("a"), child("b")], name="part", ledger=ledger))
        complete(full, "a", "b")
        self.assertEqual(guard.gate(guard.Ledger(Path(ledger)), part, "b", guard.plan_fingerprints(part)).action, "done")

    def test_a_running_record_blocks_while_its_process_lives_and_becomes_interrupted_when_it_is_gone(self):
        plan = guard.load_plan(write_plan(self.dir, [child("a")]))
        ledger = guard.Ledger(Path(plan["ledger"]))
        fps = guard.plan_fingerprints(plan)
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            ledger.put("a", {"id": "a", "state": "running", "pid": sleeper.pid, "fingerprint": fps["a"], "history": []})
            self.assertEqual(guard.gate(ledger, plan, "a", fps).action, "blocked")
        finally:
            sleeper.kill()
            sleeper.wait()
        self.assertEqual(guard.gate(ledger, plan, "a", fps).action, "run")
        self.assertEqual(ledger.get("a")["state"], "interrupted")


class Invalidation(TempDir):
    """Expected fingerprints against recorded ones: what a change to a plan entry, the code or the data invalidates."""

    def plan(self, experiments, **top) -> dict:
        return guard.load_plan(write_plan(self.dir, experiments, **top))

    def reasons(self, plan) -> dict:
        ledger, fps = guard.Ledger(Path(plan["ledger"])), guard.plan_fingerprints(plan)
        return {e["id"]: guard.stale_reasons(ledger.get(e["id"])["fingerprint"], fps[e["id"]]) for e in plan["experiments"]}

    def gate(self, plan, exp) -> guard.Gate:
        return guard.gate(guard.Ledger(Path(plan["ledger"])), plan, exp, guard.plan_fingerprints(plan))

    def test_a_changed_prerequisite_configuration_reruns_it_and_blocks_its_dependent_until_it_has(self):
        complete(self.plan([child("a", args=["--param", "1"]), child("b")]), "a", "b")
        v2 = self.plan([child("a", args=["--param", "2"]), child("b")])
        g = self.gate(v2, "a")
        self.assertEqual(g.action, "run", "a completed under its old entry is stale, not done")
        self.assertIn("its plan entry changed", g.reason)
        g = self.gate(v2, "b")
        self.assertEqual((g.action, g.exit_code), ("blocked", guard.EXIT_BLOCKED))
        self.assertIn("requires a, which completed under an outdated configuration (its plan entry changed)", g.reason)
        complete(v2, "a")
        g = self.gate(v2, "b")
        self.assertEqual(g.action, "run", "b is stale once a has rerun under its new entry")
        self.assertIn("upstream a changed", g.reason)

    def test_a_changed_upstream_configuration_invalidates_transitively(self):
        chain = (lambda p: [child("a", args=["--param", p]), child("b"),
                            child("c", independent_of={"a": "reads only b's output"})])
        complete(self.plan(chain("1")), "a", "b", "c")
        v2 = self.plan(chain("2"))
        self.assertEqual(self.reasons(v2), {"a": ["its plan entry changed"], "b": ["upstream a changed"],
                                            "c": ["upstream b changed"]}, "c does not require a, yet a's change reaches it")
        g = self.gate(v2, "c")
        self.assertEqual(g.action, "blocked")
        self.assertIn("requires b, which completed under an outdated configuration (upstream a changed)", g.reason)

    def test_a_changed_device_invalidates_the_experiment_and_its_dependents(self):
        on = lambda device: [child("a", args=["--device", device]), child("b"), child("c")]
        complete(self.plan(on("cuda")), "a", "b", "c")
        cpu = self.plan(on("cpu"))
        self.assertEqual(self.reasons(cpu), {"a": ["its plan entry changed"], "b": ["upstream a changed"],
                                             "c": ["upstream a, b changed"]})
        self.assertEqual(self.gate(cpu, "b").action, "blocked")

    def test_changed_data_or_code_invalidates_everything_and_a_changed_description_nothing(self):
        code, data = self.dir / "model.py", self.dir / "manifest.json"
        code.write_text("v1")
        data.write_text("v1")
        files = {"code": [str(code)], "data": [str(data)]}
        plan = self.plan([child("a", estimate_hours=1, purpose="first"), child("b"), child("c")], **files)
        complete(plan, "a", "b", "c")
        data.write_text("v2")
        for exp, why in self.reasons(plan).items():
            self.assertIn(f"data changed: {data}", why, exp)
        data.write_text("v1")
        self.assertEqual(self.reasons(plan), {x: [] for x in "abc"}, "the fingerprint follows content, not file times")
        code.write_text("v2")
        for exp, why in self.reasons(plan).items():
            self.assertIn("code changed", why, exp)
        code.write_text("v1")
        reworded = self.plan([child("a", estimate_hours=5, purpose="reworded"), child("b"), child("c")], **files)
        self.assertEqual(self.reasons(reworded), {x: [] for x in "abc"}, "a purpose or an estimate is not configuration")
        self.assertEqual(self.gate(reworded, "c").action, "done")

    def test_failed_and_interrupted_prerequisites_block(self):
        plan = self.plan([child("a"), child("b")])
        ledger, fps = guard.Ledger(Path(plan["ledger"])), guard.plan_fingerprints(plan)
        for state, code in (("failed", guard.EXIT_FAILED), ("interrupted", guard.EXIT_INTERRUPTED)):
            ledger.begin("a", fps["a"], [])
            ledger.finish("a", state, code)
            g = guard.gate(ledger, plan, "b", fps)
            self.assertEqual((g.action, g.exit_code), ("blocked", guard.EXIT_BLOCKED), state)
            self.assertIn(f"requires a, which is {state}", g.reason)

    def test_an_experiment_declared_independent_keeps_its_result_when_the_other_changes(self):
        exps = (lambda p, why: [child("a"), child("b", args=["--param", p]), child("c", independent_of={"b": why})])
        complete(self.plan(exps("1", "reads only a's output")), "a", "b", "c")
        v2 = self.plan(exps("2", "reads only a's output; reworded"))
        self.assertEqual(self.reasons(v2), {"a": [], "b": ["its plan entry changed"], "c": []})
        self.assertEqual(self.gate(v2, "c").action, "done")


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

    def test_a_missing_mandatory_measurement_interrupts_instead_of_passing(self):
        good = {"private_mb": 500, "private_working_set_mb": 400}
        cases = [("no process reading", guard.CPU_POLICY, {"process": lambda: {}}, "private_mb"),
                 ("a counter call that failed and left zeros", guard.CPU_POLICY,
                  {"process": lambda: {"private_mb": 0, "private_working_set_mb": 0}}, "private_mb"),
                 ("no machine reading", guard.CPU_POLICY, {"system": lambda: {}}, "available_mb"),
                 ("no GPU counters under an active context", guard.GPU_POLICY, {"gpu": lambda: None}, "gpu dedicated_mb"),
                 ("a GPU counter that reads zero under an active context", guard.GPU_POLICY,
                  {"gpu": lambda: {"dedicated_mb": 0, "shared_mb": 0}}, "gpu dedicated_mb"),
                 ("no shared-memory reading under an active context", guard.GPU_POLICY, {"gpu": lambda: {"dedicated_mb": 900, "shared_mb": None}}, "gpu shared_mb"),
                 ("no device reading", guard.GPU_POLICY, {"device": lambda: None}, "device_free_mb")]
        for name, policy, sources, text in cases:
            with self.subTest(name):
                waits = []
                dog = guard.Watchdog(policy, self.pause, **{"process": lambda: dict(good), "system": lambda: {"available_mb": 8000},
                                                            "gpu": lambda: {"dedicated_mb": 900, "shared_mb": 0}, "device": lambda: 9000,
                                                            **sources}, clock=lambda: 0.0, active=lambda: True, enforced=True,
                                     wait=waits.append)
                with self.assertRaises(guard.Interrupt) as e:
                    dog.poll()
                self.assertIn("mandatory measurements missing", str(e.exception))
                self.assertIn(text, str(e.exception))
                self.assertEqual(len(waits), guard.MISSING_TRIES - 1)

    def test_a_reading_that_recovers_on_a_retry_passes_and_counts_as_complete(self):
        readings = [None, None, {"dedicated_mb": 900, "shared_mb": 0}]
        dog = guard.Watchdog(guard.GPU_POLICY, self.pause, process=lambda: {"private_mb": 500, "private_working_set_mb": 400},
                             system=lambda: {"available_mb": 8000}, gpu=lambda: readings.pop(0), device=lambda: 9000,
                             clock=lambda: 0.0, active=lambda: True, enforced=True, wait=lambda s: None)
        dog.poll()
        self.assertEqual((dog.complete, dog.complete_gpu, dog.retries), (1, 1, 2))
        self.assertTrue(all(c["ok"] for c in dog.checks()))

    def test_gpu_counters_are_not_due_before_the_process_holds_a_context(self):
        dog = guard.Watchdog(guard.GPU_POLICY, self.pause, process=lambda: {"private_mb": 500, "private_working_set_mb": 400},
                             system=lambda: {"available_mb": 8000}, gpu=lambda: None, device=lambda: None, clock=lambda: 0.0,
                             active=lambda: False, enforced=True, wait=lambda s: None)
        dog.poll()
        self.assertEqual((dog.complete, dog.complete_gpu), (1, 0))

    def test_a_watchdog_that_never_sampled_fails_its_own_check(self):
        dog = guard.Watchdog(guard.CPU_POLICY, self.pause, enforced=True)
        self.assertEqual([c["ok"] for c in dog.checks()], [False])

    def test_preflight_refuses_a_missing_reading(self):
        with self.assertRaises(guard.ResourceError) as e:
            guard.preflight(guard.CPU_POLICY, system=lambda: {}, enforced=True)
        self.assertEqual(e.exception.code, guard.EXIT_RESOURCES)

    @unittest.skipUnless(os.name == "nt", "Windows memory counters")
    def test_the_windows_counters_read(self):
        p, s = guard.process_memory(), guard.system_memory()
        self.assertGreater(p["private_mb"], 0)
        self.assertGreater(p["private_working_set_mb"], 0)
        self.assertGreater(s["available_mb"], 0)
        g = guard.gpu_process_memory()
        self.assertTrue(g is None or set(g) == {"dedicated_mb", "shared_mb"})


class Processes(TempDir):
    """Stand-in experiments, each its own process. $M5_SPAWN_LOG records every process started."""

    def setUp(self):
        super().setUp()
        self.spawns = self.dir / "spawns.log"
        self.env = {**os.environ, "PYTHONPATH": str(REPO), "M5_SPAWN_LOG": str(self.spawns),
                    "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}

    def spawned(self) -> list[str]:
        return self.spawns.read_text(encoding="utf-8").split() if self.spawns.exists() else []

    def run_plan(self, path, **kw) -> tuple[int, list[str]]:
        """The runner's exit code and the experiments whose process it started, in order."""
        before = len(self.spawned())
        code, _ = capture(m5_queue.run, path, env=self.env, pause_file=self.dir / "PAUSE", **kw)
        return code, self.spawned()[before:]


class Queue(Processes):
    """The runner on stand-in experiments."""

    def test_a_failed_prerequisite_blocks_its_dependents_but_not_declared_independent_experiments(self):
        path = write_plan(self.dir, [child("a"), child("b", code=1), child("c"), child("d", independent_of={"b": "x", "c": "y"})])
        self.assertEqual(self.run_plan(path), (guard.EXIT_FAILED, ["a", "b", "d"]), "c is never started; d still runs")
        ledger = guard.Ledger(self.dir / "ledger" / "t")
        self.assertEqual([(ledger.get(x) or {}).get("state") for x in "abcd"], ["completed", "failed", None, "completed"])
        summary = ledger.get("queue_summary")
        self.assertEqual([e.get("exit_code", e.get("action")) for e in summary["experiments"]], [0, 1, "blocked", 0])
        self.assertEqual(self.run_plan(path, only={"c"}), (guard.EXIT_BLOCKED, []), "c selected alone is refused without a process")

    def test_a_stale_downstream_result_is_rerun_not_skipped(self):
        exps = lambda p: [child("a", args=["--param", p]), child("b")]
        self.assertEqual(self.run_plan(write_plan(self.dir, exps("1"))), (0, ["a", "b"]))
        path = write_plan(self.dir, exps("2"))
        self.assertEqual(self.run_plan(path), (0, ["a", "b"]), "b completed under a's old entry runs again")
        self.assertEqual(self.run_plan(path), (0, []), "both are current now")

    def test_resumption_recomputes_only_what_is_not_complete(self):
        flag = self.dir / "interrupt_b"
        flag.write_text("")
        path = write_plan(self.dir, [child("a", estimate_hours=1), child("b", args=["--interrupt-once", str(flag)], estimate_hours=2),
                                     child("c", estimate_hours=4)])
        self.assertEqual(self.run_plan(path), (guard.EXIT_INTERRUPTED, ["a", "b"]), "nothing starts after an interruption")
        summary = guard.Ledger(self.dir / "ledger" / "t").get("queue_summary")
        self.assertEqual(summary["remaining"], ["b", "c"])
        self.assertEqual(summary["eta_hours"], 0.25 * (2 + 4), "a took seconds against 1 h: the ratio is clamped at 0.25")
        self.assertEqual(self.run_plan(path), (0, ["b", "c"]), "a is not recomputed")
        self.assertEqual(self.run_plan(path), (0, []), "a complete plan starts no process")

    def test_a_crash_exits_5_with_its_traceback_logged(self):
        crash = write_plan(self.dir, [child("a"), child("x", crash=True)], name="crash")
        self.assertEqual(self.run_plan(crash), (guard.EXIT_CRASHED, ["a", "x"]))
        rec = guard.Ledger(self.dir / "ledger" / "crash").get("x")
        self.assertEqual(rec["state"], "crashed")
        self.assertIn("planted crash", Path(rec["failure_log"]).read_text(encoding="utf-8"))

    def test_the_pause_file_stops_the_runner_before_it_starts(self):
        path = write_plan(self.dir, [child("a")])
        (self.dir / "PAUSE").write_text("")
        self.assertEqual(self.run_plan(path), (guard.EXIT_INTERRUPTED, []))
        self.assertTrue((self.dir / "PAUSE").exists())
        self.assertEqual(self.run_plan(path, resume=True), (0, ["a"]), "--resume deletes the pause file and runs")
        self.assertFalse((self.dir / "PAUSE").exists())

    def test_a_draft_plan_does_not_run(self):
        path = write_plan(self.dir, [child("a")], draft=True)
        self.assertEqual(self.run_plan(path), (2, []))

    def test_status_reports_states_reasons_and_the_eta_and_changes_nothing(self):
        exps = lambda p: [child("a", args=["--param", p], estimate_hours=1), child("b", estimate_hours=2),
                          child("c", args=["--device", "cuda"], estimate_hours=0.5)]
        path = write_plan(self.dir, exps("1"))
        code, out = capture(m5_queue.status, path, pause_file=self.dir / "PAUSE")
        self.assertEqual(code, 0)
        self.assertFalse((self.dir / "ledger").exists(), "status on a new plan creates no ledger")
        self.assertIn("[a] not run", out)
        complete(guard.load_plan(path), "a", "b")
        path = write_plan(self.dir, exps("2"))
        (self.dir / "PAUSE").write_text("")
        before = snapshot(self.dir / "ledger")
        code, out = capture(m5_queue.status, path, pause_file=self.dir / "PAUSE")
        self.assertEqual(code, 0)
        self.assertIn("[a] completed; outdated: its plan entry changed", out)
        self.assertIn("[b] completed; outdated: upstream a changed", out)
        self.assertIn("requires a, which completed under an outdated configuration", out)
        self.assertIn("[c] not run", out)
        self.assertIn("device cuda", out)
        self.assertIn("PAUSE: present", out)
        self.assertIn("ETA 3.50 h for 3 experiments not yet current", out)
        env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")}
        with mock.patch.dict(os.environ, env, clear=True):
            code, alias = capture(m5_queue.main, ["--plan", str(path), "--dry-run"])
        self.assertEqual(code, 0, "status needs none of the run's environment variables")
        self.assertIn("[b] completed; outdated: upstream a changed", alias)
        self.assertEqual(snapshot(self.dir / "ledger"), before, "status wrote nothing")
        self.assertEqual(self.spawned(), [])

    def test_the_eta_scales_the_remaining_estimates_by_the_measured_ratio_within_bounds(self):
        self.assertEqual(m5_queue.revised_eta([1.0, 0.5, None], []), (1.0, 1.5, 1), "ratio 1 until one completes")
        self.assertEqual(m5_queue.revised_eta([1.0, 0.5], [(2.0, 1.0), (1.0, 1.0)]), (1.5, 2.25, 0))
        self.assertEqual(m5_queue.revised_eta([1.0], [(10.0, 1.0)])[0], 4.0)
        self.assertEqual(m5_queue.revised_eta([1.0], [(0.01, 1.0)])[0], 0.25)

    def test_worst_orders_exit_codes_by_severity(self):
        self.assertEqual(m5_queue.worst([0, 3, 1]), 1)
        self.assertEqual(m5_queue.worst([0, 5, 4]), 4)
        self.assertEqual(m5_queue.worst([0, 0]), 0)


class PauseResume(Processes):
    """--pause, --gpu-check and --resume against a live runner, through the command line where it is the user's path."""

    def lines(self, path: Path) -> list[int]:
        return [int(x) for x in path.read_text(encoding="utf-8").split()] if path.exists() else []

    def test_pause_waits_for_the_checkpoint_and_resume_continues_from_it(self):
        pause_file = self.dir / guard.PAUSE_FILE
        ckpt, steps = self.dir / "w.ckpt", self.dir / "w.steps"
        path = write_plan(self.dir, [{"id": "w", "module": "tests.m5_queue_worker", "estimate_hours": 0.01, "args": [
            "--steps", "60", "--checkpoint", str(ckpt), "--step-log", str(steps), "--pause-file", str(pause_file)]}])
        ledger = guard.Ledger(self.dir / "ledger" / "t")
        cli = [sys.executable, "-m", "scripts.q1_4.m5_queue", "--plan", str(path)]
        runner = subprocess.Popen(cli, cwd=self.dir, env=self.env, stdout=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 30
            while len(self.lines(steps)) < 3:
                self.assertIsNone(runner.poll(), "the runner is still running")
                self.assertLess(time.monotonic(), deadline, "the worker made three steps")
                time.sleep(0.05)
            code, out = capture(m5_queue.pause, path, pause_file=pause_file, wait=30, poll=0.1)
            self.assertEqual(code, 0, out)
            rec = ledger.get("w")
            self.assertFalse(guard.pid_alive(rec["pid"]), "pause returns only after the worker's process has exited")
            self.assertEqual((rec["state"], rec["exit_code"]), ("interrupted", guard.EXIT_INTERRUPTED))
            saved = int(ckpt.read_text())
            self.assertEqual(self.lines(steps), list(range(1, saved + 1)), "the checkpoint holds the last step done")
            self.assertLess(saved, 60)
            self.assertEqual(runner.wait(timeout=30), guard.EXIT_INTERRUPTED)
        finally:
            if runner.poll() is None:
                runner.kill()
                runner.wait()
        code, out = capture(m5_queue.gpu_check, path, smi=lambda: ([(4_000_000_000, "game.exe", 4000)], "stub"))
        self.assertEqual(code, 0, out)
        self.assertIn("released", out)
        resumed = subprocess.run(cli + ["--resume"], cwd=self.dir, env=self.env, stdout=subprocess.DEVNULL, timeout=60)
        self.assertEqual(resumed.returncode, 0)
        self.assertFalse(pause_file.exists())
        rec = ledger.get("w")
        self.assertEqual((rec["state"], rec["resumed_from"]), ("completed", saved), "resumed from the checkpoint, not step 0")
        self.assertEqual(self.lines(steps), list(range(1, 61)), "every step ran exactly once across the pause")
        self.assertEqual(self.spawned(), ["w", "w"])

    def test_a_finished_process_its_parent_has_not_waited_for_is_not_alive(self):
        done = self.dir / "done"
        p = subprocess.Popen([sys.executable, "-c", f"open({str(done)!r}, 'w').close()"])
        try:
            deadline = time.monotonic() + 30
            while guard.pid_alive(p.pid):
                self.assertLess(time.monotonic(), deadline, "a finished child counts as exited before anyone waits for it")
                time.sleep(0.05)
            self.assertTrue(done.exists(), "it was alive until it had finished its work")
        finally:
            p.wait()
        self.assertTrue(guard.pid_alive(os.getpid()))

    def test_pause_waits_for_a_directly_launched_experiment_to_exit_not_for_its_record(self):
        pause_file = self.dir / "PAUSE"
        steps = self.dir / "w.steps"
        path = write_plan(self.dir, [{"id": "w", "module": "tests.m5_queue_worker", "args": [
            "--steps", "200", "--checkpoint", str(self.dir / "w.ckpt"), "--step-log", str(steps), "--pause-file", str(pause_file),
            "--linger", "1"]}])
        worker = subprocess.Popen([sys.executable, "-m", "tests.m5_queue_worker", *guard.load_plan(path)["experiments"][0]["args"],
                                   "--plan", str(path), "--experiment", "w"], env=self.env)
        try:
            deadline = time.monotonic() + 30
            while not self.lines(steps):
                self.assertLess(time.monotonic(), deadline, "the worker started")
                time.sleep(0.05)
            code, out = capture(m5_queue.pause, path, pause_file=pause_file, wait=30, poll=0.1)
            self.assertEqual(code, 0, out)
            self.assertIsNotNone(worker.poll(), "the process had exited, not only recorded its outcome")
            self.assertEqual(worker.returncode, guard.EXIT_INTERRUPTED)
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()

    def test_gpu_check_flags_a_live_experiment_and_an_experiment_process_on_the_gpu(self):
        path = write_plan(self.dir, [child("a")])
        ledger = guard.Ledger(self.dir / "ledger" / "t")
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            ledger.put("a", {"id": "a", "state": "running", "pid": sleeper.pid, "fingerprint": None, "history": []})
            code, out = capture(m5_queue.gpu_check, path, smi=lambda: ([], "stub"))
            self.assertEqual(code, 1, out)
            self.assertIn("NOT released: a is alive", out)
            ledger.finish("a", "interrupted", guard.EXIT_INTERRUPTED)
            code, out = capture(m5_queue.gpu_check, path, smi=lambda: ([(sleeper.pid, "python.exe", 900)], "stub"))
            self.assertEqual(code, 1, out)
            self.assertIn(f"NOT released: process {sleeper.pid} holds the GPU", out)
            self.assertIn("the ledger records this process for a (interrupted)", out)
        finally:
            sleeper.kill()
            sleeper.wait()
        code, out = capture(m5_queue.gpu_check, path, smi=lambda: (None, "nvidia-smi is not on PATH"))
        self.assertEqual(code, 0, out)
        self.assertIn("nvidia-smi is not on PATH", out)

    def test_gpu_check_never_imports_torch(self):
        path = write_plan(self.dir, [child("a")])
        script = ("import sys; from scripts.q1_4 import m5_queue; "
                  f"m5_queue.gpu_check({str(path)!r}, smi=lambda: ([], 'stub')); sys.exit(int('torch' in sys.modules))")
        r = subprocess.run([sys.executable, "-c", script], cwd=REPO, env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)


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
