"""Checkpoint C2's follow-up on the equivalence stage's failed H-F certificate (docs/research/Q1.4_M5.md, C2.4): does
the on-support excess shrink if L-BFGS keeps going, and are H-F's factors balanced where the excess lies?

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_certificate [--rounds 4] [--threads 6] [--root data/arrays] [--out outputs/q1_4]

From the stored H-F fit on the 1M-game subsample, runs rounds of at most 100 L-BFGS iterations, each from an empty
memory with no tolerance (scipy stops a round early when F stops falling at machine precision). After the stored fit
and after each round it records F per game, the largest certificate and its group, the certificate split at H-C's
rank (on-support deviation, off-support value) per group, and the balance of the factors per group. Writes
outputs/q1_4/m5/c2/certificate.json. Nothing is stored in the fit store.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, tune
from src import dataset, lowrank, splits
from src.splits import SUBSAMPLE_KEYS

ROUND = {"maxcor": 10, "ftol": 0.0, "gtol": 0.0, "maxiter": 100, "maxfun": 400}


def state(spec_f, data_pass, phi, rank, n) -> dict:
    f, g = data_pass(lowrank.theta(spec_f, phi))
    F = lowrank.objective(spec_f, data_pass, phi)[0]
    cert = lowrank.certificate(spec_f, g)
    split = m5.support_split(spec_f, g, rank)
    return {"f_per_game": F / n, "certificate_max": float(cert.max()), "worst_group": int(cert.argmax()),
            "on_support_deviation": split["on_support_deviation"], "off_support": split["off_support"],
            "balance": lowrank.balance(spec_f, phi).tolist()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args(argv)
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    t0 = time.time()
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    s = m5.make_setup(data, reference, args.threads)
    sub = m5.subset(s, splits.subsample(data.rowid, np.ones(len(data.train.y), bool), m5.FULL_GAMES, SUBSAMPLE_KEYS[0]))
    store = tune.Store(args.out / "m5" / "c2" / "fits")
    key_c, key_f = "M52_R+0_T-2_S+0_reference_tight", f"HF_k{m5.EQUIVALENCE_K}_R+0_T-2_S+0_spectral_tight"
    for k in (key_c, key_f):
        if (store.record(k) or {}).get("games_sha") != sub.games_sha:
            raise SystemExit(f"{k} is missing or was fitted on other games; run scripts.q1_4.m5 --stages equivalence first")
    spec_c = m5.spec_for(sub, m5.check_config(m5.Config("M52", eR=0, eT=-2)))
    spec_f = lowrank.make_spec(sub.base.layout, "factorized", m5.EQUIVALENCE_K, sub.seen, spec_c.strength_lambda, spec_c.gamma, spec_c.mu)
    rank = np.array(store.record(key_c)["diagnostics"]["ranks"])
    n = len(sub.base.data.train.y)
    data_pass = lowrank.cpu_pass(m5.train_problem(sub, spec_f), args.threads)
    phi = store.theta(key_f)
    rounds = [{"round": 0, "iterations": 0, "message": "stored fit", **state(spec_f, data_pass, phi, rank, n)}]
    for r in range(1, args.rounds + 1):
        trace = m5.Trace(spec_f, data_pass, n)
        phi, info = q14.lbfgs(trace, phi, lowrank.diagonal(spec_f, sub.base.column_counts, phi), options=ROUND)
        rounds.append({"round": r, "iterations": info["iterations"], "message": info["message"], **state(spec_f, data_pass, phi, rank, n)})
        print(f"round {r}: {info['iterations']} iterations, certificate {rounds[-1]['certificate_max'] - 1:+.2e} in group "
              f"{rounds[-1]['worst_group']}, F/N change {rounds[0]['f_per_game'] - rounds[-1]['f_per_game']:.1e}", flush=True)
    out = {"games": n, "reference_rank": rank.tolist(), "round_options": ROUND, "rounds": rounds, "seconds": round(time.time() - t0, 1)}
    m5._write(args.out / "m5" / "c2" / "certificate.json", out)


if __name__ == "__main__":
    main()
