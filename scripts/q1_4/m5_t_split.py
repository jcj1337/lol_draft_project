"""What the targeted study's "specific" part is made of, and the League lookups quoted in docs/research/Q1.4_M5T.md. It reads
stored fits, the exported artifact and the validation fold, fits nothing and reads no test-fold outcome.

    python -m scripts.q1_4.m5_t_split [--out outputs/q1_4] [--skip-validation]

The convex hybrid splits a table beta into L = SVT_tau(beta) and R = beta - L (Q1.4_M5 §2.7). So R holds a slice of size tau
of every direction that L keeps, and everything that L drops. pieces() separates the two:

    inside    R along L's own singular directions, which L's shrinkage took from the shared structure
    outside   the rest, the only part that could hold effects specific to a pair

Exploratory: this was written after the study's first evaluation, on the advice of an independent review, and decides nothing.
Writes <out>/m5/t/split.json, which scripts.q1_4.m5_t_report renders. Run it after scripts/q1_4/plans/t.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scripts.q1_4 import m5, m5_t, tune
from scripts.q1_4 import spectral as sp
from scripts.q1_4.m5_t_eval import EXAMPLES, gauged, table_correlations, upper, with_tables
from src import logistic, lowrank
from src.engine import artifact
from src.logistic import GROUPS, Layout

ROLES = artifact.ROLES
DUELS = (("Sylas", "Malphite"), ("Sylas", "Shyvana"), ("Malphite", "Vayne"), ("Malphite", "Kalista"), ("Yasuo", "Heimerdinger"), ("Yasuo", "Varus"))
PARTNERS = (("adc", "Lucian"), ("adc", "Xayah"), ("adc", "Kog'Maw"), ("support", "Yuumi"))
LANES = (("mid", "Yasuo"), ("mid", "Syndra"), ("top", "Malphite"))
MIN_GAMES = 1_000
LISTED = 12


def pieces(spec: lowrank.Spec, phi: np.ndarray) -> dict:
    """{"L", "inside", "outside"}: (25, K, K) tables that add up to the fit's tables."""
    L, R = lowrank.decompose(spec, phi)
    inside = np.zeros_like(R)
    for g, (U, _, V) in enumerate(lowrank.support(spec, phi)):
        inside[g] = U @ (U.T @ R[g] @ V) @ V.T
    return {"L": L, "inside": inside, "outside": R - inside}


def fitted(store: tune.Store, key: str, layout: Layout, seen: np.ndarray) -> tuple[lowrank.Spec, np.ndarray]:
    r = store.record(key)
    spec = r["spec"]
    return lowrank.make_spec(layout, spec["form"], spec["k"], seen, spec["strength_lambda"], spec["gamma"], spec["mu"]), store.theta(key)


def composition(tables: dict, halves: dict, n: np.ndarray, code: dict) -> dict:
    """Of R, by games: how much of its sum of squares lies inside L's directions. And how each piece replicates."""
    flat = {k: np.concatenate([upper(g, v[g]) for g in range(len(GROUPS))]) for k, v in (*tables.items(), ("n", n))}
    R = flat["inside"] + flat["outside"]
    total = float(np.sum(flat["n"] * R * R))
    every = range(len(GROUPS))
    pair = lambda k, side: halves[side][k] if k != "R" else halves[side]["inside"] + halves[side]["outside"]
    rows = []
    for label, a, c, enemy, x, y in EXAMPLES:
        g = GROUPS.index((ROLES.index(a), ROLES.index(c), enemy))
        rows.append({"label": label, **{k: float(tables[k][g, code[x], code[y]]) for k in tables}})
    return {"share_inside": float(np.sum(flat["n"] * flat["inside"] ** 2)) / total, "share_outside": float(np.sum(flat["n"] * flat["outside"] ** 2)) / total,
            "share_cross": float(2 * np.sum(flat["n"] * flat["inside"] * flat["outside"])) / total,
            "correlation_L_R": m5_t.weighted_corr(flat["n"], flat["L"], R),
            "between_halves": {k: table_correlations(pair(k, "A"), pair(k, "B"), n, every)["pooled"] for k in ("L", "inside", "outside", "R")}, "examples": rows}


def forecasts(out: Path, layout: Layout, theta: np.ndarray, tables: dict, cc: np.ndarray, alpha: np.ndarray) -> dict:
    """Validation loss with each piece of R added to the shared-only model, in the engine's gauge."""
    from scripts.q1_3.benchmark import est, nll
    from scripts.q1_4 import logistic as q14
    from scripts.q1_4 import m5_eval
    from src import dataset
    from src.evaluation import mean
    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    va, base = data.validation, alpha[data.validation.platform]
    zero = np.zeros(len(va.y))

    def draft(th: np.ndarray) -> np.ndarray:
        return logistic.logits(layout, logistic.BLOCKS, th, va.champ, va.patch, zero, 2)
    own = logistic.gauge_fix(layout, theta, cc).copy()
    own[layout.strength_size:] = 0.0
    part = {k: draft(with_tables(layout, v)) for k, v in tables.items()}
    shared = draft(own) + part["L"]
    z = {"shared only": shared, "with the slice inside L": shared + part["inside"], "with the rest": shared + part["outside"],
         "whole model": shared + part["inside"] + part["outside"]}
    raw = {k: nll(base + v, va.y) for k, v in z.items()}
    cal, slopes = {}, {}
    for k, v in z.items():
        zc, slopes[k] = m5_eval.calibrated(base + v, base, va.y)
        cal[k] = nll(zc, va.y)
    first = "shared only"
    return {"games": len(va.y), "slopes": slopes, "loss": {k: {"raw": float(raw[k].mean()), "calibrated": float(cal[k].mean())} for k in z},
            "against_shared_only": {k: {"raw": est(mean(raw[first] - raw[k]), data.player), "calibrated": est(mean(cal[first] - cal[k]), data.player)} for k in z if k != first}}


def league(a: artifact.Artifact, code: dict, names: list[str]) -> dict:
    """The lookups quoted in the text, from the exported model in log-odds before its calibration slope."""
    T, n = a.pairs.astype(np.float64), a.support.astype(np.float64)
    strength = a.strength.astype(np.float64).mean(axis=0)
    index = {(rp["first"], rp["second"], rp["enemy"]): g for g, rp in enumerate(a.manifest["role_pairs"])}

    def leave_out(t: float, games: float, one: float, other: float) -> float:
        """The effect against all the other partners: with pick-weighted means of 0, theirs average -w t / (1 - w)."""
        return t * (1 + sum(games / total / (1 - games / total) for total in (one, other)))
    duels = {}
    for x, y in DUELS:
        rows = []
        for (p, q, enemy), g in index.items():
            if not enemy:
                continue
            for first, second, sign in ((x, y, 1.0), (y, x, -1.0)) if p != q else ((x, y, 1.0),):
                i, j = code[first], code[second]
                if n[g, i, j] >= MIN_GAMES:
                    roles = (p, q) if first == x else (q, p)
                    rows.append({"role": roles[0], "against": roles[1], "table": g, "games": int(n[g, i, j]), "effect": sign * float(T[g, i, j])})
        duels[f"{x} against {y}"] = sorted(rows, key=lambda r: -r["effect"])
    g, partners = index["adc", "support", False], {}
    for role, who in PARTNERS:
        i = code[who]
        games, t = (n[g, i], T[g, i]) if role == "adc" else (n[g, :, i], T[g, :, i])
        totals = n[g].sum(axis=0) if role == "adc" else n[g].sum(axis=1)
        other = ROLES.index("support" if role == "adc" else "adc")
        partners[who] = [{"partner": names[j], "games": int(games[j]), "share": float(games[j] / games.sum()), "share_of_partner": float(games[j] / totals[j]), "effect": float(t[j]),
                          "against_the_others": leave_out(float(t[j]), games[j], games.sum(), totals[j]), "partner_strength": float(strength[other, j])} for j in np.argsort(-games)[:LISTED]]
    lanes = {}
    for role, who in LANES:
        g, i = index[role, role, True], code[who]
        keep = np.flatnonzero(n[g, i] >= MIN_GAMES)
        order = keep[np.argsort(-T[g, i, keep])]
        lanes[f"{who} {role}"] = [{"against": names[j], "games": int(n[g, i, j]), "effect": float(T[g, i, j])} for j in (*order[:LISTED], *order[-LISTED:])]
    return {"duels": duels, "partners": partners, "lanes": lanes, "note": "strengths are unweighted means over the five patches"}


def process_memory(folder: Path) -> dict:
    """A fresh Python process that only loads the model in folder, in MB."""
    code = (f"from src.engine import artifact, value; m = value.PairwiseModel(artifact.load({folder.as_posix()!r})); "
            "from scripts.q1_4.m5_guard import process_memory; import json; print(json.dumps(process_memory()))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()
    folder = args.out / "m5" / "t"
    exported = Path("outputs/models") / json.loads((folder / "t8_export.json").read_text(encoding="utf-8"))["stages"]["t_export"]["versions"]["M5.2F"]
    a = artifact.load(exported)
    names = [c["name"] for c in a.manifest["champions"]]
    code = {nm: i for i, nm in enumerate(names)}
    layout = Layout(len(a.manifest["patches"]), len(names))
    n = a.support.astype(np.float64)
    counts = [np.triu(n[g], 1) if lowrank.is_lane(g) else n[g] for g in range(len(GROUPS))]
    cc = np.concatenate([a.strength_support.astype(np.float64).ravel(), *(c.ravel() for c in counts)])
    seen = a.strength_support.sum(axis=0) > 0
    final = json.loads((folder / "t3_tune.json").read_text(encoding="utf-8"))["stages"]["t_tune"]["final"]["key"]
    spec, phi = fitted(tune.Store(folder / "fits" / "full"), final, layout, seen)
    tables = {k: gauged(layout, v, cc) for k, v in pieces(spec, phi).items()}
    halves = {side: {k: gauged(layout, v, cc) for k, v in pieces(*fitted(tune.Store(folder / "fits" / f"full_{side}"), final, layout, seen)).items()} for side in "AB"}
    gap = float(np.abs(tables["L"] - a.shared).max()), float(np.abs(sum(tables.values()) - a.pairs).max())
    if max(gap) > 1e-6:
        raise SystemExit(f"the rebuilt tables differ from the artifact by {gap}")
    out = {"version": a.manifest["version"], "fit": final, "rebuilt_against_artifact": {"shared": gap[0], "pairs": gap[1]},
           "composition": composition(tables, halves, n, code), "league": league(a, code, names), "loaded_process_mb": process_memory(exported),
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not args.skip_validation:
        out["validation"] = forecasts(args.out, layout, lowrank.theta(spec, phi), tables, cc, np.asarray(a.manifest["baseline"]["log_odds_by_server"]))
    m5._write(folder / "split.json", out)
    print(f"wrote {folder / 'split.json'}")


if __name__ == "__main__":
    main()
