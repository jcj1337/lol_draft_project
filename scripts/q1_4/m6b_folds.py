"""Five-fold cross-fitted offsets for M6-R at full scale (docs/research/Q1.4_M6.md, checkpoint B, §B2).

Each training game takes its offset from the engine's configuration fitted on the four fifths of the training games that do
not contain it. A fold fit is built like M5T's half-fold fits (m5_t.halves): its own counts, seen sets and LR3 start from its
own games, the whole training fold's lambda^EB (D-142) and the full scope's cross-fitted mu^EB, the selected configuration
replayed from M5T's stored search, and the strengths and shared part without R in the engine's gauge (m6_eval.half_models).
Validation games take the engine's own log-odds, and the mean of the five fold models is kept beside it, so the evaluation
can measure what the engine knows beyond a fold fit.

Fits are stored under outputs/q1_4/m5/t/fits/full_K<k> with m5's fingerprints, so a rerun reuses every finished fold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.q1_3.benchmark import est, nll
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_d, m5_engine, m5_t, m6_eval, tune
from src import lowrank, splits
from src.engine import artifact
from src.evaluation import mean
from src.logistic import GROUPS, Layout

FOLDS, FOLD_KEY, THREADS = 5, 0x4A1F5, 6
OOF, BASE = "out of fold", "baseline"


def fold_of(rowid: np.ndarray) -> np.ndarray:
    """The fold, 0 to FOLDS - 1, of each training game by a keyed hash of its rowid, independent of the halves' key."""
    return np.minimum((splits.unit(rowid, FOLD_KEY) * FOLDS).astype(np.int64), FOLDS - 1).astype(np.uint8)


def context(data: q14.Data, smoke: bool, log) -> m5_d.Context:
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    ns = argparse.Namespace(out=Path("outputs/q1_4/m6/b/smoke") if smoke else Path("outputs/q1_4"), smoke=smoke, stages="t_halves", name="m6b_folds", threads=THREADS, plan=None,
                            allow_cpu_fallback=False)
    return m5_d.Context(ns, log, data, m5.make_setup(data, reference, THREADS), gpu=True)


def fold_scope(cx, parent: m5_d.Scope, k: int) -> m5_d.Scope:
    """parent's games outside fold k with their own counts and seen sets, the whole fold's lambda^EB, and LR3 at parent's
    exponents fitted on these games as their start."""
    s = m5.subset(parent.s, fold_of(parent.s.base.data.rowid) != k)
    s = s._replace(base=s.base._replace(pen=parent.s.base.pen))
    store = tune.Store(cx.root / "fits" / f"{parent.name}_K{k}")
    exps = parent.lr3.get("exps", m5.SELECTED)
    ref, r = m5_d.lr3_fit(cx, s, exps, store, f"{parent.name}_K{k}")
    info = {"key": ref.key, "exps": exps, "source": "fitted on these games at the whole fold's penalties", "validation": r["validation"],
            "seconds": r.get("seconds"), "passes": r.get("passes")}
    return m5_d.Scope(f"{parent.name}_K{k}", s, ref, store, parent.scale, info)


def fit_folds(cx, log) -> tuple[m5.Config, dict]:
    """The selected hybrid on each fold's complement, from its own LR3. One fold's games are in memory at a time."""
    m5_t.ready(cx)
    st = m5_t.full_study(cx)
    if cx.args.smoke:
        pen, cfg = m5_t.penalty(cx, st), st.select()
    else:
        with st.replaying():
            pen, cfg = m5_t.penalty(cx, st), st.select()
    st.release()
    out = {}
    for k in range(FOLDS):
        sc = fold_scope(cx, st.sc, k)
        hs = m5_t.HybridStudy(cx, sc, cx.gpu, True)
        hs.with_mu(np.asarray(pen["mu_eb"]), {"rule": pen["rule"], "source": "the full scope's"})
        phi, r = hs.final(m5_d.Family("M52F", "from_lr3", hs.from_lr3, None, 0.0), cfg)
        hs.release()
        out[k] = {"games": len(sc.s.base.data.train.y), "lr3": sc.lr3, "fit": m5_d.fit_summary(r)}
        log(f"fold {k}: {out[k]['games']:,} games, {r.get('passes')} passes, {r.get('seconds', 0):.0f} s, validation {r['validation']:.6f}")
        del hs, phi, sc
    return cfg, out


def fold_models(cx, cfg: m5.Config) -> list[dict]:
    """Each fold fit's strengths and shared tables in the engine's gauge, as m6_eval.half_models builds the halves'."""
    parent = m6_eval.parent_artifact()
    layout, n = Layout(len(parent.manifest["patches"]), len(parent.manifest["champions"])), parent.support.astype(np.float64)
    cc = np.concatenate([parent.strength_support.astype(np.float64).ravel(),
                         *((np.triu(n[g], 1) if lowrank.is_lane(g) else n[g]).ravel() for g in range(len(GROUPS)))])
    seen = parent.strength_support.sum(0) > 0
    key = f"{m5.config_key(cfg)}_from_lr3_tight"
    return [m5_engine.shared_model(tune.Store(cx.root / "fits" / f"full_K{k}"), key, layout, seen, cc) for k in range(FOLDS)]


def stage_folds(out: Path, data: q14.Data, args, log) -> dict:
    cx = context(data, args.smoke, log)
    cfg, fits = fit_folds(cx, log)
    engine = artifact.load_selected()
    alpha = np.asarray(engine.manifest["baseline"]["log_odds_by_server"])
    tr, va = data.train, data.validation
    if args.smoke:
        # The smoke fits have their own seen sets, so the engine's gauge does not apply; the residual's smoke run trains on the
        # baseline instead, which tests its mechanics and nothing about the folds.
        b, v = alpha[tr.platform].astype(np.float32), alpha[va.platform]
        arrays = {OOF: b, BASE: b, "v engine": v, "v mean of folds": v, "v baseline": v}
        np.savez(out / "offsets.npz", **arrays)
        return {"config": m5.config_key(cfg), "folds": fits, "fold_key": hex(FOLD_KEY), "offsets_sha256": m6_eval.sha(arrays), "hard": cx.hard}
    models = fold_models(cx, cfg)
    fold = fold_of(data.rowid)
    base, base_v = alpha[tr.platform], alpha[va.platform]
    oof = np.empty(len(tr.y), np.float32)
    for k, m in enumerate(models):
        rows = np.flatnonzero(fold == k)
        oof[rows] = base[rows] + m6_eval.draft_part(m["S"], m["L"], tr.champ[rows], tr.patch[rows]).sum(1, dtype=np.float64)
    some = m6_eval.pick(data, m6_eval.SAMPLE_GAMES)
    blocks_oof = np.empty((len(some), 4), np.float32)
    for k, m in enumerate(models):
        rows = some[fold[some] == k]
        blocks_oof[fold[some] == k] = m6_eval.draft_part(m["S"], m["L"], tr.champ[rows], tr.patch[rows])
    blocks_engine = m6_eval.draft_part(engine.strength.astype(np.float64), engine.pairs.astype(np.float64), tr.champ[some], tr.patch[some])
    v_engine = m6_eval.draft_part(engine.strength.astype(np.float64), engine.pairs.astype(np.float64), va.champ, va.patch)
    v_folds = np.mean([m6_eval.draft_part(m["S"], m["L"], va.champ, va.patch) for m in models], axis=0)
    calibration = {"engine on its own training games": m6_eval.calibration(blocks_engine, base[some], tr.y[some]),
                   "out of fold, training games": m6_eval.calibration(blocks_oof, base[some], tr.y[some]),
                   "engine, validation": m6_eval.calibration(v_engine, base_v, va.y),
                   "mean of the folds, validation": m6_eval.calibration(v_folds, base_v, va.y)}
    z = {"engine": base_v + v_engine.sum(1, dtype=np.float64), "mean of folds": base_v + v_folds.sum(1, dtype=np.float64), BASE: base_v}
    arrays = {OOF: oof, BASE: base.astype(np.float32), **{f"v {k}": a for k, a in z.items()}}
    np.savez(out / "offsets.npz", **arrays)
    behind = est(mean(nll(z["mean of folds"], va.y) - nll(z["engine"], va.y)), data.player)
    kept = m6_eval.added_part(blocks_oof, blocks_engine - blocks_oof, base[some], tr.y[some])
    return {"config": m5.config_key(cfg), "fold_key": hex(FOLD_KEY), "folds": fits, "calibration": calibration, "engine - mean of folds": behind,
            "multiplier on the engine's gain over the folds, training games": kept, "offsets_sha256": m6_eval.sha(arrays), "hard": cx.hard}
