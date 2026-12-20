"""Checkpoint C2's test of §9.4's per-gradient-component tolerance (1e-10 |g| + 1e-14) at stationary points: is the
GPU's disagreement with the CPU larger than the CPU's disagreement with itself when only the order of the games
changes? (docs/research/Q1.4_M5.md, C2.5.)

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_summation [--threads 6] [--root data/arrays] [--out outputs/q1_4]

On the equivalence stage's 1M-game subsample, at the subsample LR3, the H-C fit, the H-F fit and a perturbed point,
the data gradient is computed four ways: the CPU pass, the CPU pass on the same games in a keyed random order, and
the GPU pass on each order. A gradient component that cancels to near zero at a stationary point carries a rounding
error proportional to the sum of its terms' magnitudes, which a tolerance relative to |g| does not allow for.
Writes outputs/q1_4/m5/c2/summation.json: for each point and pair, the largest ratio to §9.4's tolerance, the
relative difference in norm, and the relative F difference.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_torch, tune
from src import dataset, lowrank, splits
from src.splits import SUBSAMPLE_KEYS

ORDER_SEED = 20261220


def compare(f_a: float, g_a: np.ndarray, f_b: float, g_b: np.ndarray) -> dict:
    return {"f_relative": abs(f_a - f_b) / abs(f_b),
            "tolerance_ratio": float(np.max(np.abs(g_a - g_b) / (m5.GPU_RELATIVE * np.abs(g_b) + m5.GPU_ABSOLUTE))),
            "norm_relative": float(np.linalg.norm(g_a - g_b) / np.linalg.norm(g_b))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args(argv)
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    t0 = time.time()
    gpu = m5_torch.available("cuda")
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    s = m5.make_setup(data, reference, args.threads)
    sub = m5.subset(s, splits.subsample(data.rowid, np.ones(len(data.train.y), bool), m5.FULL_GAMES, SUBSAMPLE_KEYS[0]))
    store = tune.Store(args.out / "m5" / "c2" / "fits")
    spec_c = m5.spec_for(sub, m5.check_config(m5.Config("M52", eR=0, eT=-2)))
    spec_f = lowrank.make_spec(sub.base.layout, "factorized", m5.EQUIVALENCE_K, sub.seen, spec_c.strength_lambda, spec_c.gamma, spec_c.mu)
    keys = {"subsample LR3": f"lr3_g{m5.FULL_GAMES}_LR3_S+0_L-1_X-1_A-1_tight", "H-C fitted": "M52_R+0_T-2_S+0_reference_tight",
            "H-F fitted": f"HF_k{m5.EQUIVALENCE_K}_R+0_T-2_S+0_spectral_tight"}
    for k in keys.values():
        if (store.record(k) or {}).get("games_sha") != sub.games_sha:
            raise SystemExit(f"{k} is missing or was fitted on other games; run scripts.q1_4.m5 --stages equivalence first")
    thetas = {"subsample LR3": store.theta(keys["subsample LR3"]), "H-C fitted": lowrank.theta(spec_c, store.theta(keys["H-C fitted"])),
              "H-F fitted": lowrank.theta(spec_f, store.theta(keys["H-F fitted"]))}
    thetas["perturbed"] = thetas["H-C fitted"] + np.random.default_rng(0).normal(0.0, 1e-2, len(thetas["H-C fitted"]))
    problem = m5.train_problem(sub, spec_c)
    order = np.random.default_rng(ORDER_SEED).permutation(len(problem.y))
    shuffled = problem._replace(champ=problem.champ[order], patch=problem.patch[order], offset=problem.offset[order], y=problem.y[order])
    passes = {"cpu": lowrank.cpu_pass(problem, args.threads), "cpu_shuffled": lowrank.cpu_pass(shuffled, args.threads)}
    if gpu:
        passes.update(gpu=m5_torch.DevicePass(problem, "cuda"), gpu_shuffled=m5_torch.DevicePass(shuffled, "cuda"))
    out = {"games": len(problem.y), "order_seed": ORDER_SEED, "gpu": gpu, "points": {}}
    for name, theta in thetas.items():
        r = {k: p(theta) for k, p in passes.items()}
        pairs = [("cpu_shuffled", "cpu")] + ([("gpu", "cpu"), ("gpu_shuffled", "gpu"), ("gpu", "cpu_shuffled")] if gpu else [])
        out["points"][name] = {f"{a} vs {b}": compare(*r[a], *r[b]) for a, b in pairs}
    out["seconds"] = round(time.time() - t0, 1)
    path = args.out / "m5" / "c2" / "summation.json"
    m5._write(path, out)
    print(json.dumps(out["points"], indent=1))


if __name__ == "__main__":
    main()
