"""Renders M6's records (scripts/q1_4/m6.py) as outputs/q1_4/m6/report.md and figures/curves.png. Reads no data. Differences are
in nats x 1e-3 with player-clustered 95% intervals, positive when the first model is better.

    .venv\\Scripts\\python -m scripts.q1_4.m6 --stage report
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.p0.audit import table
from scripts.q1_4.m5_t_report import AXIS, SERIES, STYLE

STAGES = ("offsets", "bench", "pilot", "followup", "evaluate", "latency")


def ci(e: dict, scale: float = 1e3, digits: int = 3) -> str:
    return f"{scale * e['value']:.{digits}f} [{scale * e['low']:.{digits}f}, {scale * e['high']:.{digits}f}]"


def offsets(r: dict) -> list[str]:
    fmt = lambda s: f"{s['value']:.3f} ({s['se']:.3f})"
    c = r["composition"]
    return ["## 1. The fixed log-odds", "", "Multipliers that the games put on each part of the draft effect, with standard errors. One means the right size.", "",
            table(["Forecast, games", "Log loss", "Whole draft part", "Strengths", "Allies", "Lanes", "Cross-role"],
                  [[k, f"{v['log_loss']:.6f}", fmt(v["slope"]), *(fmt(b) for b in v["blocks"].values())] for k, v in r["calibration"].items()]), "",
            f"Engine - mean of the halves on validation: {ci(r['engine - mean of halves'])}.", "",
            "Multiplier that games put on the engine's gain over the halves, added to an out-of-fold forecast: " + ", ".join(f"{k} {x:.2f}" for k, x in r["multiplier on the engine's gain over the halves"].items()) + ".", "",
            "### Composition probe", "", f"Counts of {c['labels']} hand-written champion labels per team, fitted on all training games. Champions without a label: {', '.join(c['unlabelled']) or 'none'}.", "",
            table(["Probe", "Coefficients", "Gain over the engine on validation", "RMS effect, log-odds"],
                  [[k, c[k]["coefficients"], ci(c[k]["gain"], digits=4), f"{c[k]['rms_f']:.4f}"] for k in ("counts and squares", "indicators")]), "",
            f"Beyond pairs, indicators - counts and squares: **{ci(c['beyond pairs'], digits=4)}**.", ""]


def bench(r: dict) -> list[str]:
    rows = [[x["mixer"], x["precision"], x["batch"], f"{x['games_per_second']:,.0f}", f"{x['low']:,.0f} to {x['high']:,.0f}", f"{x['ms_per_step']:.1f}", f"{x['peak_allocated_mb']:.0f}"] for x in r["rows"]]
    v = r["versions"]
    return ["## 2. GPU benchmark", "", f"{v['cuda_device']}, torch {v['torch']}. Median and range of {r['blocks']} interleaved blocks after a warmup block. The pilots use "
            f"{r['choice']['precision']} with batches of {r['choice']['batch']:,}.", "",
            table(["Network", "Precision", "Batch", "Training games per second", "Range", "ms per step", "Peak allocated MB"], rows), "",
            table(["Scoring on the GPU, float32", "Drafts", "Median ms", "95th percentile ms"], [[k, x["drafts"], f"{x['median_ms']:.2f}", f"{x['p95_ms']:.2f}"] for k, x in r["scoring"].items()]), "",
            f"Memory reserved by torch over the whole benchmark: {r['reserved_mb']:.0f} MB.", ""]


def pilots(p: dict, follow: dict, e: dict) -> list[str]:
    rows = []
    for name, r in {**p["runs"], **follow["runs"]}.items():
        h = r["history"]
        best = max(h, key=lambda x: x["validation_gain"])
        rows.append([name, r["steps"], f"{r['seconds']:.0f}", f"{r['games_seen'] / r['seconds']:,.0f}", f"{1e3 * h[-1]['train_gain']:.2f}", f"{1e3 * h[-1]['validation_gain']:.3f}",
                     f"{1e3 * best['validation_gain']:.3f} at {best['epoch']:.0f}", f"{h[0]['gradient_norm']:.3f} to {h[-1]['gradient_norm']:.3f}", f"{h[-1]['rms_f']:.3f}"])
    out = ["## 3. Optimization", "", "Gains are over each fit's own fixed log-odds: the engine for a residual, the server baseline for a standalone fit. The training gain is over the steps since the "
           "evaluation before the last, on the fit's own offsets, or over all steps for the follow-up (S4, SP4, R4). The best epoch is a diagnostic. No result uses it.", "",
           table(["Fit", "Steps", "Seconds", "Games per second", "Training gain", "Validation gain, last step", "Best validation gain at epoch", "Gradient norm, first and last reading", "RMS f"], rows), ""]
    out += ["### The follow-up's choices", "", "Gains on 500,000 training games that no fit reads.", "", table(["Fit", "Development gain"], [[k, f"{1e3 * v:.3f}"] for k, v in follow["development_gains"].items()]), "",
            "Chosen: " + ", ".join(e["chosen"].values()) + ". Below, the chosen fit is named by its family and size.", ""]
    res = e["results"]
    residual, alone = [n for n in res if "multiplier" in res[n]], [n for n in res if "multiplier" not in res[n]]
    out += ["## 4. Against the engine's model on validation", "", f"Engine: {e['engine_log_loss']:.6f}. The known part is the engine's gain over the mean of the halves. Scaling it alone changes the engine by {ci(e['engine, known parts scaled'])}.", "",
            table(["Residual fit", "Log loss", "Engine + f", "Scaled f beyond the known part", "Multiplier on f", "Engine + f, least-played quarter", "Mean of halves + f", "Share of f explained by known parts"],
                  [[n, f"{x['log_loss']:.6f}", ci(x["against engine"]), ci(x["scaled beyond known parts"]), ci(x["multiplier"], 1, 2), ci(x["thin"]),
                    ci(x["on the mean of the halves, against engine"]), "" if x["explained_by_known_parts"] is None else f"{100 * x['explained_by_known_parts']:.0f}%"] for n, x in ((n, res[n]) for n in residual)]), "",
            table(["Standalone fit", "Log loss", "Gain over the server baseline", "Against the engine", "Correlation with the engine's draft part", "Weight in a blend with the engine", "Blend against the engine"],
                  [[n, f"{x['log_loss']:.6f}", f"{1e3 * (e['baseline_log_loss'] - x['log_loss']):.3f}", ci(x["against engine"]), f"{x['correlation_with_engine']:.3f}" if "blend" in x else "", ci(x["blend"], 1, 3) if "blend" in x else "",
                    ci(x["blended against engine"]) if "blend" in x else ""] for n, x in ((n, res[n]) for n in alone)]), "",
            "### Effects beyond pairs", "", "The rest is what the closest sum of strengths and pairs leaves of `f`.", "",
            table(["Network", "Share of f's variance in the rest", "RMS of the rest", "Multiplier on the pair part", "Multiplier on the rest", "Gain of the rest"],
                  [[n, f"{100 * x['share_of_variance']:.0f}%", f"{x['rms_rest']:.4f}", ci(x["multiplier_pairs"], 1, 2), ci(x["multiplier_rest"], 1, 2), ci(x["gain_of_rest"])] for n, x in e["beyond pairs"].items()]), "",
            "### Contrasts", "", table(["First - second", "Difference"], [[k, ci(v)] for k, v in e["paired"].items()]), "",
            "### Gates of M5T §5.1 that apply to a pilot", "",
            table(["Fit", "Calibration slope", "Least-played quarter's slope", "Largest reliability gap, points", "Passed"],
                  [[n, ci(x["gates"]["all_games"]["slope"], 1), ci(x["gates"]["thin_quartile"]["slope"], 1), f"{x['gates']['largest_gap_points']:+.2f}", "yes" if x["gates"]["passed"] else "no"]
                   for n, x in res.items() if "gates" in x]), "",
            "### The rule of section 6", ""]
    rows = [[k, *(f"{1e3 * g['value']:.3f}" for g in v["gains"]), ci(v["projected"]), f"{1e3 * v['high']:.3f}",
             ci(v["multiplier"], 1, 2) if v["multiplier"] else "", "yes" if v["proceeds"] else "no"] for k, v in e["rules"].items()]
    return out + [table(["Model", "500k", "1M", "2M", "Projected to 8.0M", "Upper end used", "Multiplier at 2M", "Earns full-scale training"], rows), ""]


def latency(r: dict) -> list[str]:
    return ["## 5. Scoring in numpy on one CPU thread", "", table(["Work", "Median ms", "95th percentile ms", "Runs"],
                                                                  [[k, f"{x['median_ms']:.2f}", f"{x['p95_ms']:.2f}", x["runs"]] for k, x in r["numpy_one_thread"].items()]), "",
            "Parameters: " + ", ".join(f"{k} {v:,}" for k, v in r["parameters"].items()) + ".", ""]


def figure(p: dict, e: dict, folder: Path) -> list[str]:
    try:
        import matplotlib
    except ImportError:
        return ["Figures not drawn: matplotlib is not installed.", ""]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained")
        left.axhline(0, color=AXIS, lw=1)
        for color, (name, label) in zip((SERIES[0], SERIES[4], SERIES[1]), {"S 2M": "Standalone attention", "R 2M": "Residual attention", "P 2M": "Residual, pairs only"}.items()):
            h = p["runs"][name]["history"]
            left.plot([x["epoch"] for x in h], [1e3 * x["validation_gain"] for x in h], color=color, lw=2, marker="o", ms=6, markeredgecolor="white", label=label)
        left.set(title="First round, 2M games: every network overfits", xlabel="Epoch", ylabel="Validation gain over its fixed log-odds, nats x 10$^{-3}$", xticks=[2, 4, 6, 8])
        left.legend(loc="lower left")
        gain = lambda n: 1e3 * (e["baseline_log_loss"] - e["results"][n]["log_loss"])
        right.axhline(1e3 * (e["baseline_log_loss"] - e["engine_log_loss"]), color=AXIS, lw=1)
        right.annotate("engine's model, 8.0M games", (0, 1e3 * (e["baseline_log_loss"] - e["engine_log_loss"])), textcoords="offset points", xytext=(0, 4), fontsize=8)
        for color, (family, label) in zip(SERIES, {"S4": "Attention", "SP4": "Neural pairs", "Pooled counting": "Counting model"}.items()):
            right.plot([0, 1, 2], [gain(f"{family} {n}") for n in ("500k", "1M", "2M")], color=color, lw=2, marker="o", ms=6, markeredgecolor="white", label=label)
        right.plot([0], [gain("M5.2F 500k, scaled")], "D", color=SERIES[3], ms=7, markeredgecolor="white", label="M5.2F")
        right.set(title="Follow-up: standalone models by training games", ylabel="Validation gain over the server baseline, nats x 10$^{-3}$", xticks=[0, 1, 2], xticklabels=["500,000", "1M", "2M"])
        right.legend(loc="lower right")
        fig.savefig(folder / "curves.png", dpi=150)
        plt.close(fig)
    return ["![Overfitting in the first round, and gains by training games in the follow-up](figures/curves.png)", ""]


def write(root: Path) -> Path:
    r = {s: json.loads((root / f"{s}.json").read_text(encoding="utf-8")) for s in STAGES}
    checks = [h for x in r.values() for h in x.get("computed", x).get("hard", []) if h["value"] is not None]
    gpu, stopped = json.loads((root / "gpu_budget.json").read_text(encoding="utf-8")), r["pilot"]["stopped"] or r["followup"]["stopped"]
    spent = {s: x.get("computed", x["run"]) for s, x in r.items()}
    out = ["# M6 checkpoint A, records", "", "Rendered by `python -m scripts.q1_4.m6 --stage report`. The reading of these numbers is in `docs/research/Q1.4_M6.md`.", "",
           *offsets(r["offsets"]), *bench(r["bench"]), *pilots(r["pilot"], r["followup"], r["evaluate"]), *figure(r["pilot"], r["evaluate"], root / "figures"), *latency(r["latency"]),
           "## 6. The runs", "", f"{sum(h['ok'] for h in checks)} of {len(checks)} hard checks with a reading pass, each from the run that did the work. The follow-up's are missing, because a cached rerun overwrote them. GPU time used so far: {gpu['used_seconds']:.0f} of {gpu['limit_seconds']:.0f} s." + (f" The pilots stopped early: {stopped}." if stopped else ""), "",
           table(["Stage", "Device", "Seconds", "Peak private MB", "Peak GPU MB, sampled", "Lowest free memory MB"],
                 [[s, x["device"], f"{x['seconds']:.0f}", x["memory"].get("peak_private_mb"), x["watchdog"]["peak"]["gpu_dedicated_mb"] or "",
                   x["watchdog"]["lowest_available_mb"] or ""] for s, x in spent.items()]), ""]
    path = root / "report.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {path}")
    return path
