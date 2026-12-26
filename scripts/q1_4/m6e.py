r"""M6 checkpoint E (docs/research/Q1.4_M6.md §E3 and §E4): checkpoint D's selected stack K4 with checkpoint B's three-seed
standalone transformer, from stored validation effects. Nothing trains. Every model refits all its weights jointly, cross-fitted
between the validation halves (m6_eval.blended), as checkpoints C and D scored.

    $env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"
    .venv\Scripts\python -m scripts.q1_4.m6e --plan scripts/q1_4/plans/m6e.json --experiment e1_evaluate
    .venv\Scripts\python -m scripts.q1_4.m6e --report     # outputs/q1_4/m6/e/report.md from evaluate.json, reads no data

Runs only when plans/m6d.json's ledger records the fits stage as completed under the current training code and data, so every
stored fit carries the fingerprint the current code gives it. Reads training and validation games, never a test-fold outcome.
Writes outputs/q1_4/m6/e/evaluate.json, and benchmark.json (§E3.4's recipe) only when every check passes.
"""
from __future__ import annotations

import argparse
import functools
import json
import operator
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from scripts.p0.build import peak_memory_mb
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_guard, m5_t_eval, m6, m6_eval, m6b, m6b_eval, m6c, m6c_eval, m6d, m6d_eval
from scripts.q1_4.m5_eval import CALIBRATION_KEY
from scripts.q1_4.m6b_report import ci, table
from src import dataset, splits
from src.evaluation import brier, mean, sigmoid, subset_mean

OUT = Path("outputs/q1_4/m6/e")
CODE = (*m6d.EVAL_FILES, "scripts/q1_4/m6e.py")
PRODUCTION = "outputs/models/m6stack70-1619-1623-cdc26f8d"
MODELS: dict[str, tuple[str, ...]] = {
    "C": ("E", "P20"),
    "K4": ("E", "P50", *m6d_eval.DIVERSE),
    "CT": ("E", "P20", "S3"),
    "K4T": ("E", "P50", *m6d_eval.DIVERSE, "S3"),
}
CONTRASTS: dict[str, tuple[str, str]] = {
    "attention adds to K4": ("K4", "K4T"),
    "K4T over CT": ("CT", "K4T"),
    "K4 over CT": ("CT", "K4"),
    "attention adds to C": ("C", "CT"),
    "K4 over C": ("C", "K4"),
}
TESTED = ("attention adds to K4", "K4T over CT")
CHANGES: dict[str, tuple[str, str]] = {"adding attention to K4": ("K4", "K4T"), "adding attention to C": ("C", "CT"), "K4 instead of C": ("C", "K4")}
RECORDED = {"K4": (m6d.OUT / "evaluate.json", ("candidates", "K4", "blend")),
            "C": (m6c.OUT / "evaluate.json", ("curve", "20", "blend", "nested")),
            "CT": (m6c.OUT / "evaluate.json", ("references", "candidate + B's attention"))}
SCORING = ("logit P(blue wins) = server baseline + constant + the sum of weight x component; each component is the equal-weight mean "
           "of its members' validation effects, and E is the engine's draft log-odds minus the baseline")


def members() -> dict[str, tuple[Path, list[str]]]:
    """Each averaged component's store and member fit names in seed order: D's by its fits stage's record, B's chosen M6-S."""
    d = json.loads((m6d.OUT / "fits.json").read_text(encoding="utf-8"))["fits"]
    s = m6b_eval.finals(m6b.OUT)["S"]
    return {"P50": (m6d.OUT, d["P"]), "P20": (m6d.OUT, d["P"][:m6d_eval.C_SEEDS]), **{k: (m6d.OUT, d[k]) for k in m6d_eval.DIVERSE},
            "S3": (m6b.OUT, s["finals"][s["chosen"]])}


def retained(c: dict, h: dict) -> dict:
    """§E3.1: attention keeps complementary information after K4 if Holm rejects; it regains priority if the lower bound reaches C3.6's delta."""
    return {"retained": bool(h["rejected"]), "priority": bool(c["log_loss"]["low"] >= m6c_eval.DELTA)}


def benchmark(c: dict, h: dict) -> str:
    """§E3.2: K4T replaces CT if Holm rejects and the improvement is positive in each validation half on its own."""
    return "K4T" if h["rejected"] and min(c["halves"]) > 0 else "CT"


def changes(za: np.ndarray, zb: np.ndarray, y: np.ndarray, thin: np.ndarray) -> dict:
    """§E4: how forecast b moves from forecast a on the same games. A winner flips when the forecast crosses 50%."""
    flip = (za > 0) != (zb > 0)
    n = int(flip.sum())
    dp = 100 * np.abs(sigmoid(zb) - sigmoid(za))
    q90, q99 = np.quantile(dp, (0.9, 0.99))
    return {"flips": float(flip.mean()), "flips_thin": float(flip[thin].mean()), "flipped_games": n,
            "b_correct_on_flipped": float(((zb > 0) == (y == 1))[flip].mean()) if n else None,
            "abs_dp_pp": {"mean": float(dp.mean()), "median": float(np.median(dp)), "q90": float(q90), "q99": float(q99), "max": float(dp.max()),
                          **{f"share_above_{t}": float((dp > t).mean()) for t in (1, 2, 5)}},
            "rms_logodds": float(np.sqrt(np.mean((zb - za) ** 2))), "corr_logodds": float(np.corrcoef(za, zb)[0, 1])}


def score(comp: dict[str, np.ndarray], fits: dict[str, int], base: np.ndarray, y: np.ndarray, player: np.ndarray, thin: np.ndarray) -> dict:
    """The models, contrasts, tests, rules and forecast changes, from the components' validation effects alone."""
    ref = nll(m6_eval.blended(base, [comp["E"]], y), y)
    half = splits.unit(np.arange(len(y)), CALIBRATION_KEY) < 0.5
    rows, games = {}, {}
    for m, names in MODELS.items():
        parts = [comp[c] for c in names]
        z = m6_eval.blended(base, parts, y)
        q = sigmoid(z)
        row, _ = m6b_eval.describe(z, y, player, thin, ref)
        correct = np.where(q == 0.5, 0.5, (q > 0.5) == (y == 1))
        assert abs(correct.mean() - row["accuracy"]) <= 1e-12, f"{m}: per-game accuracy disagrees with describe's"
        fitted = m5_t_eval.scales(np.column_stack([np.ones(len(y)), *parts]), base, y)
        rows[m] = row | {"components": list(names), "fits": sum(fits[c] for c in names), "constant_whole_fold": est(fitted[0], player),
                         "weights_whole_fold": {c: est(s, player) for c, s in zip(names, fitted[1:])}}
        games[m] = {"loss": nll(z, y), "brier": brier(q, y), "correct": correct, "z": z}

    def contrast(a: str, b: str) -> dict:
        ga, gb = games[a], games[b]
        d = ga["loss"] - gb["loss"]
        e = est(mean(d), player)
        return {"models": [a, b], "log_loss": e, "brier": est(mean(ga["brier"] - gb["brier"]), player), "accuracy": est(mean(gb["correct"] - ga["correct"]), player),
                "halves": [float(d[half].mean()), float(d[~half].mean())], "thin": est(subset_mean(d, thin), player), "p_one_sided": m6d_eval.one_sided_p(e)}
    contrasts = {k: contrast(a, b) for k, (a, b) in CONTRASTS.items()}
    tests = m6d_eval.holm({k: contrasts[k]["p_one_sided"] for k in TESTED})
    a_c, a_k = (games[a]["loss"] - games[b]["loss"] for a, b in (CONTRASTS["attention adds to C"], CONTRASTS["attention adds to K4"]))
    absorbed = est(mean(a_c - a_k), player)
    return {"engine_reference_log_loss": float(ref.mean()), "models": rows, "contrasts": contrasts, "tests": tests,
            "rules": {"E3.1 retained information": retained(contrasts["attention adds to K4"], tests["attention adds to K4"]),
                      "E3.2 benchmark": benchmark(contrasts["K4T over CT"], tests["K4T over CT"]),
                      "E3.3 absorption": {"A_C minus A_K4": absorbed, "share absorbed": float(1 - a_k.mean() / a_c.mean()),
                                          "H-E2 supported": bool(absorbed["low"] > 0)}},
            "changes": {k: changes(games[a]["z"], games[b]["z"], y, thin) for k, (a, b) in CHANGES.items()},
            "correlation_with_S3": {c: float(np.corrcoef(comp["S3"], v)[0, 1]) for c, v in comp.items() if c != "S3"}}


def recipe(model: str, row: dict, stores: dict[str, tuple[Path, list[str]]]) -> dict:
    """§E3.4's benchmark.json: what rebuilds the benchmark from the stores, for a future reranker."""
    selected = json.loads(Path("outputs/models/index.json").read_text(encoding="utf-8"))["selected"]
    offsets = m6b.OUT / "offsets.npz"
    parts = {}
    for c in MODELS[model]:
        if c == "E":
            parts[c] = {"artifact": f"outputs/models/{selected}", "offsets": offsets.as_posix(), "offsets_sha256": m5_guard.file_sha(m5_guard.REPO / offsets)}
        else:
            out, names = stores[c]
            parts[c] = {"store": (out / "fits").as_posix(), "members": names, "weighting": "equal",
                        "fingerprints": {n: m6b_eval.record(out, n)["fingerprint"] for n in names}}
    return {"model": model, "components": list(MODELS[model]), "parts": parts, "constant_whole_fold": row["constant_whole_fold"],
            "weights_whole_fold": row["weights_whole_fold"], "validation_log_loss_cross_fitted": row["log_loss"], "scoring": SCORING,
            "production_candidate": {"model": "K4", "artifact": PRODUCTION}}


def evaluate(data: q14.Data) -> tuple[dict, dict]:
    engine, base, hard = m6c_eval.engine_parts(data, False)
    y = data.validation.y
    drift = abs(float(nll(m6_eval.with_constant(engine, y), y).mean()) - m6_eval.ENGINE_LOSS)
    hard.append(check(f"the engine model's validation loss against the recorded {m6_eval.ENGINE_LOSS}", drift, "at most 1e-6", ok=drift <= 1e-6))
    stores = members()
    comp = {"E": engine - base} | {c: m6d_eval.Members(out, {c: names}).average(m6d_eval.picks(c, range(len(names)))) for c, (out, names) in stores.items()}
    del engine
    r = score(comp, {"E": 0} | {c: len(names) for c, (_, names) in stores.items()}, base, y, data.player, m6_eval.thin_games(data.validation.champ))
    del comp
    for m, (path, keys) in RECORDED.items():
        recorded = functools.reduce(operator.getitem, keys, json.loads(path.read_text(encoding="utf-8")))["against engine"]["value"]
        drift = abs(r["models"][m]["against engine"]["value"] - recorded)
        hard.append(check(f"{m}'s gain against the engine reproduces {path.as_posix()}", drift, "at most 1e-9", ok=drift <= 1e-9))
    r["hard"] = hard
    chosen = r["rules"]["E3.2 benchmark"]
    return r, recipe(chosen, r["models"][chosen], stores)


def run() -> tuple[dict, dict]:
    t0 = time.time()
    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    r, rec = evaluate(data)
    memory = peak_memory_mb()
    r["hard"] = data.hard + r["hard"] + m5.policy_checks(m5_guard.CPU_POLICY, memory, None)
    r["run"] = {"seconds": round(time.time() - t0, 1), "memory": memory, "commit": m5_t_eval.git_commit(),
                "code": {p: m5_guard.file_sha(m5_guard.REPO / p) for p in CODE}}
    return r, rec


def k3(x: float) -> str:
    return f"{1e3 * x:.3f}"


def render(ev: dict) -> str:
    """report.md from evaluate.json alone."""
    models, contrasts, rules = ev["models"], ev["contrasts"], ev["rules"]
    terms = list(dict.fromkeys(c for r in models.values() for c in r["components"]))
    e31, e33 = rules["E3.1 retained information"], rules["E3.3 absorption"]
    moves = [[k, f"{100 * c['flips']:.2f}", f"{100 * c['flips_thin']:.2f}", c["flipped_games"],
              "" if c["b_correct_on_flipped"] is None else f"{100 * c['b_correct_on_flipped']:.1f}",
              *(f"{c['abs_dp_pp'][q]:.3f}" for q in ("mean", "median", "q90", "q99", "max")),
              *(f"{100 * c['abs_dp_pp'][f'share_above_{t}']:.2f}" for t in (1, 2, 5)), f"{c['rms_logodds']:.4f}", f"{c['corr_logodds']:.5f}"]
             for k, c in ev["changes"].items()]
    return "\n".join([
        "# M6 checkpoint E: K4 and the transformer, from stored validation effects", "",
        "Validation fold, every weight cross-fitted between its halves, differences paired by game with player-clustered 95% intervals. "
        "Log loss (nats) and Brier in 10^-3, accuracy in percent and its differences in percentage points. No test-fold outcome was read.", "",
        "## Models", "",
        table(["model", "log loss", "gain over engine", "thin quarter", "accuracy %", "Brier", "AUC", "calibration slope", "gates", "fits", "weights"],
              [[k, k3(r["log_loss"]), ci(r["against engine"]), ci(r["thin"]), f"{100 * r['accuracy']:.3f}", k3(r["brier"]), f"{r['auc']:.4f}",
                ci(r["gates"]["all_games"]["slope"], 1), "passed" if r["gates"]["passed"] else "failed", r["fits"], len(r["components"])]
               for k, r in models.items()]), "",
        "## Contrasts: improvement of the second model over the first", "",
        table(["contrast", "models", "log loss", "Brier", "accuracy pp", "halves", "thin quarter", "one-sided p"],
              [[k, " to ".join(c["models"]), ci(c["log_loss"]), ci(c["brier"]), ci(c["accuracy"], 100), " / ".join(k3(h) for h in c["halves"]),
                ci(c["thin"]), f"{c['p_one_sided']:.3g}"] for k, c in contrasts.items()]), "",
        "## Tests and rules", "",
        table(["hypothesis", "one-sided p", "Holm-adjusted", "rejected at 5%"],
              [[k, f"{t['p']:.3g}", f"{t['adjusted']:.3g}", "yes" if t["rejected"] else "no"] for k, t in ev["tests"].items()]), "",
        f"- E3.1: attention retains complementary information after K4 (H-E1): {'yes' if e31['retained'] else 'no'}. "
        f"Priority under C3.6 (lower bound at least {k3(m6c_eval.DELTA)}): {'yes' if e31['priority'] else 'no'}.",
        f"- E3.2: the predictive benchmark is {rules['E3.2 benchmark']}. The production candidate stays K4 ({PRODUCTION}).", "",
        "## Absorption", "",
        f"A_C - A_K4, per game: {ci(e33['A_C minus A_K4'])}. H-E2 supported: {'yes' if e33['H-E2 supported'] else 'no'}. "
        f"Share of attention's value K4 absorbs, point estimate: {100 * e33['share absorbed']:.1f}%.", "",
        "S3's correlation with each component: " + ", ".join(f"{c} {v:.4f}" for c, v in ev["correlation_with_S3"].items()) + ".", "",
        "## How much the forecasts move", "",
        table(["change", "winner flips %", "thin quarter %", "flipped games", "new model right on flips %", "mean abs dp, pp", "median", "q90", "q99",
               "max", "> 1 pp %", "> 2 pp %", "> 5 pp %", "RMS log-odds", "corr log-odds"], moves), "",
        "## Whole-fold constant and weights", "",
        table(["model", "constant", *terms], [[k, ci(r["constant_whole_fold"], 1),
                                               *(ci(r["weights_whole_fold"][c], 1) if c in r["weights_whole_fold"] else "" for c in terms)]
                                              for k, r in models.items()]), "",
        "## Hard checks", "",
        table(["check", "value", "expected", "ok"], [[h["check"], h["value"], h["expected"], h["ok"]] for h in ev["hard"]]), ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--experiment")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--report", action="store_true", help="write report.md from evaluate.json; reads no data")
    args = ap.parse_args(argv)
    if args.report:
        (OUT / "report.md").write_text(render(json.loads((OUT / "evaluate.json").read_text(encoding="utf-8"))), encoding="utf-8")
        print(f"wrote {OUT / 'report.md'}")
        return
    if args.plan is None or args.experiment is None:
        ap.error("a run belongs to a plan: pass --plan and --experiment (D-122), or --report")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory check")
    plan = m5_guard.load_plan(args.plan)
    if missing := sorted(set(CODE) - set(plan["code"])):
        ap.error(f"{args.plan} must list {missing} under \"code\"")
    ledger, fps = m5_guard.Ledger(Path(plan["ledger"])), m5_guard.plan_fingerprints(plan)
    gate = m5_guard.gate(ledger, plan, args.experiment, fps, rerun=args.rerun)
    print(f"gate {args.experiment}: {gate.action}: {gate.reason}", flush=True)
    if gate.action != "run":
        sys.exit(gate.exit_code)
    train = m5_guard.load_plan(m6d.TRAIN_PLAN)
    fits = m5_guard.Ledger(Path(train["ledger"])).get("d1_fits")
    if fits is None or fits["state"] != "completed" or fits["fingerprint"] != m5_guard.plan_fingerprints(train)["d1_fits"]:
        print("checkpoint D's fits stage is not recorded as completed under the current training code and data", flush=True)
        sys.exit(m5_guard.EXIT_BLOCKED)
    m5_guard.preflight(m5_guard.CPU_POLICY)
    OUT.mkdir(parents=True, exist_ok=True)
    ledger.begin(args.experiment, fps[args.experiment], list(argv if argv is not None else sys.argv[1:]))
    try:
        r, rec = run()
        (OUT / "evaluate.json").write_text(json.dumps(r, indent=1, default=m6.plain), encoding="utf-8")
        failed = [h["check"] for h in r["hard"] if not h["ok"]]
        if not failed:
            (OUT / "benchmark.json").write_text(json.dumps(rec, indent=1, default=m6.plain), encoding="utf-8")
        print(f"wrote {OUT / 'evaluate.json'}{'' if failed else ' and benchmark.json'}; failed checks: {failed or 'none'}")
        code = m5_guard.EXIT_FAILED if failed else m5_guard.EXIT_OK
        ledger.finish(args.experiment, "failed" if failed else "completed", code, failed_checks=failed)
    except Exception as e:
        traceback.print_exc()
        code = m5_guard.EXIT_CRASHED
        ledger.finish(args.experiment, "crashed", code, reason=f"{type(e).__name__}: {e}")
    sys.exit(code)


if __name__ == "__main__":
    main()
