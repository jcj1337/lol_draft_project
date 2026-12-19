"""The blocked pass of checkpoint B against the unblocked pass of checkpoint A, on the whole train fold
(docs/research/Q1.4.md, checkpoint B report). Writes outputs/q1_4/pass_bench.json.

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.pass_bench [--reps 5] [--root data/arrays] [--out outputs/q1_4]

The unblocked module is src/logistic.py at commit 6ba9747, read with git show. For each model the
script checks that both passes return the same bits at the counting warm start, then times loss_grad
alternately, old then new, at 6 threads and at 1 thread. Reads no test-fold outcome (logistic.load).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import logistic as q14
from src import dataset, logistic
from src.logistic import MODELS, Layout, Problem

UNBLOCKED_COMMIT = "6ba9747"
FILES = ("scripts/q1_4/pass_bench.py", "src/logistic.py")


def unblocked():
    source = subprocess.run(["git", "show", f"{UNBLOCKED_COMMIT}:src/logistic.py"], capture_output=True, text=True,
                            check=True, encoding="utf-8").stdout
    path = Path(tempfile.mkdtemp()) / "logistic_unblocked.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("logistic_unblocked", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(data: q14.Data, reference_tau2, reps: int) -> dict:
    t0 = time.time()
    old = unblocked()
    tr = data.train
    layout = Layout(*data.shape[:2])
    counts = counting.count(*tr, data.shape)
    pen, tau_check = q14.penalties(counts, reference_tau2)
    eb = q14.penalty_vector(layout, pen)
    r = {"hard": [*data.hard, tau_check], "sources": data.sources, "games": len(tr.y), "reps": reps,
         "unblocked_commit": UNBLOCKED_COMMIT, "models": {}}
    for name, blocks in MODELS.items():
        theta = q14.warm_start(layout, blocks, counts, q14.EB_PRIOR)
        new_pr = Problem(layout, blocks, tr.champ, tr.patch, counts.alpha[tr.platform], tr.y, eb)
        old_pr = new_pr._replace(layout=old.Layout(*layout))
        f_old, g_old = old.loss_grad(old_pr, theta, 6)
        f_new, g_new = logistic.loss_grad(new_pr, theta, 6)
        same = f_old == f_new and bool(np.array_equal(g_old, g_new))
        r["hard"].append(check(f"{name}: blocked and unblocked loss_grad give the same bits on the train fold", same, True))
        timing = {}
        for threads in (6, 1):
            seconds = {"unblocked": [], "blocked": []}
            for _ in range(reps if threads == 6 else max(3, reps - 2)):
                for kind, fn, pr in (("unblocked", old.loss_grad, old_pr), ("blocked", logistic.loss_grad, new_pr)):
                    start = time.perf_counter()
                    fn(pr, theta, threads)
                    seconds[kind].append(time.perf_counter() - start)
            timing[str(threads)] = {k: q14.spread(v) for k, v in seconds.items()}
            timing[str(threads)]["speedup"] = timing[str(threads)]["unblocked"]["median"] / timing[str(threads)]["blocked"]["median"]
            q14.mark(t0, f"{name} {threads} threads: unblocked {timing[str(threads)]['unblocked']['median']:.2f} s, "
                         f"blocked {timing[str(threads)]['blocked']['median']:.2f} s")
        r["models"][name] = timing
    finish(r, t0, FILES)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    t0 = time.time()
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    r = run(data, reference, args.reps)
    r["run"]["seconds_with_load"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    q14.write(r, args.out / "pass_bench.json")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'pass_bench.json'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
