"""Checkpoint C2's comparison of the full-scale M5.1 pilot fit (k = 8, kappa_F = 1) with the selected LR3, the
pooled counting control and M5.0's post-hoc compression of LR3 to the same rank (docs/research/Q1.4_M5.md, C2
step 7). The pilot is untuned, so nothing here judges H1.8, H1.9 or HM1 to HM7.

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_pilot [--threads 6] [--root data/arrays] [--out outputs/q1_4]
    python -m scripts.q1_4.m5_pilot --report [--out outputs/q1_4]

Models on the validation fold, each scored by scripts.q1_4.evaluate.metrics (log loss, gain over the side-and-server
baseline with player-clustered intervals, calibration intercept and slope, accuracy, AUC, Brier score, gain per patch):

    M51_pilot          scripts.q1_4.m5's full fit, read from outputs/q1_4/m5/c2/fits and checked against this setup
    M51_start          its spectral start: LR3's centred tables truncated to rank 8 (lanes 16), unweighted, which is
                       M5.0's unweighted compression modulo main effects
    weighted_k8        M5.0's weighted compression of LR3's tables to rank 8 with LR3's strengths (plug-in)
    weighted_k8_refit  the same tables with the strengths refitted (M5.0's strength_refit_weighted_k8)
    LR3                the selected LR3 (D-070)
    pooled             the pooled counting control, its prior tuned on validation as in Q1.4

M51_pilot_slope rescales M51_pilot's draft log-odds by the slope fitted on validation (counting.calibrate), as Q1.4
did for LR3_slope. It is optimistic by construction and only says how much of the pilot's loss is overconfidence.
Then paired log-loss differences with player-clustered intervals, the training log loss of each model with
interaction tables, and how far M51_pilot's forecasts move from LR3's and from weighted_k8_refit's. Writes
outputs/q1_4/m5/c2/pilot.json and pilot.md. No test-fold outcome is read (scripts.q1_4.logistic.load).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from scripts.p0.audit import table
from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import evaluate, m5, pooled, report, tune
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import spectral as sp
from src import dataset, logistic, lowrank
from src.evaluation import mean, sigmoid
from src.logistic import GROUPS

FILES = ("scripts/q1_4/m5_pilot.py", "scripts/q1_4/m5.py", "scripts/q1_4/evaluate.py", "scripts/q1_4/spectral.py",
         "src/lowrank.py", "src/logistic.py", "src/evaluation.py", "scripts/q1_4/pooled.py")
K = 8
PILOT = m5.Config("M51", k=K)
RESCORE = 1e-12
PAIRS = ("pooled", "LR3", "weighted_k8", "weighted_k8_refit", "M51_start")
CONTEXT = {"LR3 - pooled": ("LR3", "pooled"), "LR3 - weighted_k8_refit": ("LR3", "weighted_k8_refit"),
           "M51_pilot_slope - weighted_k8_refit": ("M51_pilot_slope", "weighted_k8_refit"),
           "M51_pilot_slope - LR3": ("M51_pilot_slope", "LR3"),
           "weighted_k8_refit - M51_start": ("weighted_k8_refit", "M51_start")}
QUANTILES = (0.5, 0.9, 0.99, 1.0)
USED = (1e-2, 1e-4)
INTERACTIONS = ("lane", "cross_role", "ally")


def weighted_theta(layout: logistic.Layout, theta3: np.ndarray, seen: np.ndarray, blocks) -> np.ndarray:
    """LR3's coefficients with each table's seen block replaced by M5.0's weighted rank-K compression of it."""
    th = np.array(theta3, dtype=np.float64)
    for g in range(len(GROUPS)):
        T = sp.table(layout, theta3, g).copy()
        T[np.ix_(*sp.block(g, seen))] = blocks[f"g{g}_k{K}"]
        th = sp.put_table(layout, th, g, T)
    return th


def movement(z: np.ndarray, z_ref: np.ndarray, base: np.ndarray) -> dict:
    """How far forecasts z move from z_ref: quantiles of |win-probability difference|, its mean, the share of games
    whose favourite changes, and the correlation of the draft log-odds z - base."""
    dq = np.abs(sigmoid(z) - sigmoid(z_ref))
    return {"mean_abs_dq": float(dq.mean()), "quantiles_abs_dq": {str(q): float(np.quantile(dq, q)) for q in QUANTILES},
            "favourite_changes": float(np.mean((z > 0) != (z_ref > 0))),
            "draft_logit_correlation": float(np.corrcoef(z - base, z_ref - base)[0, 1])}


def spectra(spec: lowrank.Spec, phi: np.ndarray) -> list[dict]:
    """Per group, the singular values of M5.1's fitted centred table L (k of them, 2k for lanes), and how many
    exceed each absolute level in USED: the factor penalty can leave a direction empty, so the rank a fit uses
    may be below its cap."""
    L, _ = lowrank.decompose(spec, phi)
    out = []
    for g in range(len(GROUPS)):
        cap = 2 * spec.k if sp.is_lane(g) else spec.k
        sv = np.linalg.svd(L[g], compute_uv=False)[:cap]
        out.append({"group": g, "singular_values": sv.tolist(), "used": {str(u): int(np.sum(sv > u)) for u in USED}})
    return out


def train_log_loss(s: tune.Setup, theta: np.ndarray, blocks=("strength",) + INTERACTIONS) -> float:
    tr = s.data.train
    return float(nll(logistic.logits(s.layout, blocks, theta, tr.champ, tr.patch, s.counts.alpha[tr.platform], s.threads), tr.y).mean())


def compare(args, data: q14.Data, reference_tau2, log: tune.Log) -> dict:
    t0 = time.time()
    s = m5.make_setup(data, reference_tau2, args.threads)
    b, va = s.base, data.validation
    hard = list(b.hard)
    tuning = json.loads((args.out / "tuning.json").read_text(encoding="utf-8"))
    key3 = tuning["finals"]["LR3"]["key"]
    lr3_store = tune.Store(args.out / "fits")
    r3 = lr3_store.record(key3)
    theta3 = lr3_store.theta(key3)
    spec = m5.spec_for(s, PILOT)
    key = m5.fit_key(m5.config_key(PILOT), "spectral", None)
    store = tune.Store(args.out / "m5" / "c2" / "fits")
    r = store.record(key)
    if r3 is None or r is None:
        raise SystemExit(f"missing or corrupt: {key3 if r3 is None else key}; run scripts.q1_4.tune and scripts.q1_4.m5 first")
    phi = store.theta(key)
    ref = m5.Reference(theta3, key3, s.games_sha)
    start = m5.spectral_start(spec, ref)
    hard += [check("pilot fit on this setup's training games", r["games_sha"], s.games_sha),
             check("pilot fit of this setup's spec", r["spec"]["sha256"], m5.spec_sha(spec)),
             check("pilot fit started from the selected LR3", (r["start_info"]["kind"], r["start_info"]["theta_sha256"]),
                   ("spectral", start[1]["theta_sha256"])),
             check("pilot fit passed its restart check", bool(r.get("restart", {}).get("ok")), True)]
    log(f"setup and fits loaded: pilot {key}, LR3 {key3}")

    alpha = b.counts.alpha
    base = alpha[va.platform]
    z = {"LR3": tune.validation_logits(b, "LR3", theta3),
         "M51_pilot": tune.validation_logits(b, "LR3", lowrank.theta(spec, phi)),
         "M51_start": tune.validation_logits(b, "LR3", lowrank.theta(spec, start[0]))}
    svd_r = json.loads((args.out / "m5" / "svd.json").read_text(encoding="utf-8"))
    th_w = weighted_theta(b.layout, theta3, s.seen, np.load(args.out / "m5" / "artifacts" / "weighted_blocks.npz"))
    z["weighted_k8"] = tune.validation_logits(b, "LR3", th_w)
    refit_key = f"strength_refit_weighted_k{K}"
    m50_store = tune.Store(args.out / "m5" / "fits")
    offset_va = logistic.logits(b.layout, INTERACTIONS, th_w, va.champ, va.patch, base, b.threads)
    z["weighted_k8_refit"] = logistic.logits(b.layout, ("strength",), m50_store.theta(refit_key), va.champ, va.patch, offset_va, b.threads)
    m_pooled = pooled.tune(b.counts, *va, q14.PRIORS)[0]
    z["pooled"] = q14.family_logit(q14.POOLED, m_pooled, va.champ, va.patch, va.platform)
    slope = counting.calibrate(z["M51_pilot"] - base, base, va.y)
    z["M51_pilot_slope"] = base + slope * (z["M51_pilot"] - base)
    loss = {k: nll(v, va.y) for k, v in z.items()}
    base_loss = nll(base, va.y)
    log("validation logits computed")

    refits = svd_r["stages"]["refits"]["refits"][refit_key]
    validation_record = json.loads((args.out / "validation.json").read_text(encoding="utf-8"))["models"][q14.POOLED]["validation_log_loss"]
    plug, refit = float(np.mean(loss["weighted_k8"] - loss["LR3"])), float(np.mean(loss["weighted_k8_refit"] - loss["LR3"]))
    hard += [check("M5.0 artifacts built from the selected LR3", svd_r["lr3"]["theta_sha256"], r3["theta_sha256"]),
             check("LR3 rescored validation loss equals its record", abs(float(loss["LR3"].mean()) - r3["validation"]),
                   f"at most {RESCORE:g}", ok=abs(float(loss["LR3"].mean()) - r3["validation"]) <= RESCORE),
             check("pilot rescored validation loss equals its record", abs(float(loss["M51_pilot"].mean()) - r["validation"]),
                   f"at most {RESCORE:g}", ok=abs(float(loss["M51_pilot"].mean()) - r["validation"]) <= RESCORE),
             check("weighted_k8 plug-in cost reproduces M5.0's", abs(plug - refits["plug_in_cost"]["value"]),
                   f"at most {RESCORE:g}", ok=abs(plug - refits["plug_in_cost"]["value"]) <= RESCORE),
             check("weighted_k8 refit cost reproduces M5.0's", abs(refit - refits["refit_cost"]["value"]),
                   f"at most {RESCORE:g}", ok=abs(refit - refits["refit_cost"]["value"]) <= RESCORE),
             check("pooled validation loss reproduces Q1.4's", abs(float(loss["pooled"].mean()) - validation_record),
                   f"at most {RESCORE:g}", ok=abs(float(loss["pooled"].mean()) - validation_record) <= RESCORE)]

    player, patches = data.player, data.shape[0]
    models = {k: evaluate.metrics(v, base_loss, va.y, player, va.patch, patches) for k, v in z.items()}
    paired = {f"M51_pilot - {k}": est(mean(loss[k] - loss["M51_pilot"]), player) for k in PAIRS}
    paired.update({label: est(mean(loss[q] - loss[p]), player) for label, (p, q) in CONTEXT.items()})
    thetas = {"M51_pilot": lowrank.theta(spec, phi), "LR3": theta3, "weighted_k8": th_w}
    training = {k: train_log_loss(b, th) for k, th in thetas.items()}
    out = {"hard": hard, "sources": data.sources, "train_games": len(data.train.y), "validation_games": len(va.y),
           "baseline_log_loss": float(base_loss.mean()), "pilot": {**m5._summary(r), "restart": r.get("restart")},
           "lr3": {"key": key3, "theta_sha256": r3["theta_sha256"]}, "pooled_prior": m_pooled.prior, "pilot_slope": slope,
           "models": models, "paired": paired, "training_log_loss": training,
           "movement": {"M51_pilot vs LR3": movement(z["M51_pilot"], z["LR3"], base),
                        "M51_pilot vs weighted_k8_refit": movement(z["M51_pilot"], z["weighted_k8_refit"], base),
                        "weighted_k8_refit vs LR3": movement(z["weighted_k8_refit"], z["LR3"], base)},
           "parameters": {"M51_pilot": int(lowrank.size(spec)), "LR3": int(b.layout.size)},
           "spectra": spectra(spec, phi)}
    finish(out, t0, FILES)
    return out


def _e(x: dict, scale: float = 1e3, digits: int = 3) -> str:
    return f"{x['value'] * scale:.{digits}f} [{x['low'] * scale:.{digits}f}, {x['high'] * scale:.{digits}f}]"


def render(r: dict) -> str:
    lines = report.provenance(r, "Q1.4 M5 checkpoint C2: the full-scale M5.1 pilot against LR3 and post-hoc compression",
                              "python -m scripts.q1_4.m5_pilot")
    p = r["pilot"]
    lines += ["**A feasibility pilot.** M5.1 at k = 8 and κ_F = 1, untuned. Nothing here judges a hypothesis.", "",
              f"Pilot fit `{p['key']}` on {p['device']}: {p['iterations']:,} iterations, {p['passes']:,.0f} passes, "
              f"{p['seconds']:,.0f} s, restart check moved validation {p['restart']['validation_change']:.1e}. "
              f"{r['parameters']['M51_pilot']:,} parameters against LR3's {r['parameters']['LR3']:,}.", "",
              "## Validation metrics", "",
              f"{r['validation_games']:,} validation games. Gains over the side-and-server baseline in 10⁻³ nats per game, "
              "95% intervals clustered by player.", "",
              table(["Model", "Log loss", "Gain (10⁻³)", "Calibration intercept", "Calibration slope", "Accuracy", "AUC", "Brier"],
                    [[k, f"{m['validation_log_loss']:.6f}", _e(m["delta"]), _e(m["calibration"]["intercept"], 1, 4),
                      _e(m["calibration"]["slope"], 1, 4), f"{m['accuracy']:.4f}", f"{m['auc']:.4f}", f"{m['brier']:.5f}"]
                     for k, m in r["models"].items()]), "",
              "## Paired differences", "", "Positive: the first model has the lower validation log loss. 10⁻³ nats per game.", "",
              table(["Comparison", "Difference (10⁻³)"], [[k, _e(v)] for k, v in r["paired"].items()]), "",
              "## Training log loss", "", "Mean log loss on the training games, penalties excluded.", "",
              table(["Model", "Training log loss"], [[k, f"{v:.6f}"] for k, v in r["training_log_loss"].items()]), "",
              "## How far forecasts move", "",
              table(["Pair", "Mean |Δq|", "Median", "90%", "99%", "Max", "Favourite changes", "Draft logit correlation"],
                    [[k, f"{m['mean_abs_dq']:.4f}", *(f"{m['quantiles_abs_dq'][str(q)]:.4f}" for q in QUANTILES),
                      f"{m['favourite_changes']:.4f}", f"{m['draft_logit_correlation']:.4f}"] for k, m in r["movement"].items()]), "",
              "## Directions the pilot uses", "",
              f"Singular values of each fitted centred table (cap {K}, lanes {2 * K}), and how many exceed each level.", "",
              table(["Group", "Largest", "Smallest kept", *(f"Above {u:g}" for u in USED)],
                    [[evaluate.group_name(x["group"]), f"{x['singular_values'][0]:.4f}", f"{x['singular_values'][-1]:.2e}",
                      *(x["used"][str(u)] for u in USED)] for x in r["spectra"]]), ""]
    return "\n".join(lines + report.run_lines(r))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="write pilot.md from pilot.json; reads no data")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args(argv)
    c2 = args.out / "m5" / "c2"
    if args.report:
        (c2 / "pilot.md").write_text(render(json.loads((c2 / "pilot.json").read_text(encoding="utf-8"))), encoding="utf-8")
        print(f"wrote {c2 / 'pilot.md'}")
        return
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory hard check")
    t0 = time.time()
    log = tune.Log(c2 / "logs" / "pilot.log")
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    r = compare(args, data, reference, log)
    r["run"]["seconds_with_load"] = round(time.time() - t0, 1)
    m5._write(c2 / "pilot.json", r)
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    log(f"wrote {c2 / 'pilot.json'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
