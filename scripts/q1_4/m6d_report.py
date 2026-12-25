"""Renders outputs/q1_4/m6/d/report.md and its figures from checkpoint D's records, or the same for the exploratory reading in
outputs/q1_4/m6/d/interim (scripts/q1_4/m6d_interim.py). Reads no data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.q1_4.m6b_report import BLUE, GRAY, INK, MUTED, ORANGE, ci, table

RECORDS = ("fits", "evaluate", "export")
FORMS = (("alone", "seed average alone", BLUE), ("blend", "engine + seed average", ORANGE))
CONFIG_TEXT = {"P": "M6-P (width 64, decay 0.3)", "P32": "width 32", "P128": "width 128", "W1": "decay 0.1", "W03": "decay 0.03"}
C_KEY = "C's candidate"


def load(out: Path) -> dict:
    return {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in RECORDS if (out / f"{k}.json").exists()}


def k3(x: float | None) -> str:
    return "" if x is None else f"{1e3 * x:.3f}"


def style(ax, title: str) -> None:
    ax.set_title(title, fontsize=10, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)


def curve_figure(out: Path, ev: dict, c_fit: dict | None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    sizes, curve = [int(n) for n in ev["sizes"]], ev["curve"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    grid = np.linspace(1, max(sizes), 300)
    for form, label, color in FORMS:
        means = [1e3 * curve[str(n)][form]["mean"] for n in sizes]
        lo = [1e3 * curve[str(n)][form]["min"] for n in sizes]
        hi = [1e3 * curve[str(n)][form]["max"] for n in sizes]
        ax.fill_between(sizes, lo, hi, color=color, alpha=0.14, linewidth=0)
        ax.plot(sizes, means, color=color, linewidth=2, marker="o", markersize=4, label=f"{label}: subset mean; band = subset range")
        fit = (ev["seed_curve"].get("fit") or {}).get(form)
        if fit:
            ax.plot(grid, 1e3 * (fit["g_inf"] - fit["b"] / grid), color=color, linewidth=1, linestyle="--")
        if c_fit:
            ax.plot(grid, 1e3 * (c_fit[form]["g_inf"] - c_fit[form]["b"] / grid), color=color, linewidth=1, linestyle=":")
        het = ev["heterogeneous"]["rows"]
        for name, marker in zip([k for k in het if k.startswith("Mix")], ("D", "s")):
            ax.plot([het[name]["members"]], [1e3 * het[name][form]["against engine"]["value"]], marker=marker, color=color, markerfacecolor="white",
                    markersize=7, linestyle="none", label=f"{name}, {form}" if form == "blend" else None)
        ax.annotate(label, (sizes[-1], means[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    for name, v in (("engine", 0.0),):
        ax.axhline(1e3 * v, color=MUTED, linewidth=1, linestyle="--")
        ax.annotate(name, (1, 1e3 * v), xytext=(2, 3), textcoords="offset points", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0.9, max(sizes) * 2.2)
    ax.set_xlabel("members averaged (log scale)")
    ax.set_ylabel("gain over the engine, nats x 10^-3")
    style(ax, f"Seeds to {max(sizes)}: dashed = G_inf - b/N fitted here, dotted = checkpoint C's fit on 1 to 20")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "seed_curve.png", dpi=150)
    plt.close(fig)
    return "figures/seed_curve.png"


def config_figure(out: Path, ev: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, labels = ev["configs"]["rows"], ev["configs"]["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=False)
    x = np.arange(len(labels))
    for ax, (form, label, color) in zip(axes, FORMS):
        single = [1e3 * rows[k][form]["single_seed_mean"] for k in labels]
        five = [1e3 * rows[k][form]["average"]["against engine"]["value"] for k in labels]
        inf = [1e3 * rows[k][form]["curve"]["g_inf"] if rows[k][form]["curve"] else np.nan for k in labels]
        for i, k in enumerate(labels):
            ax.scatter([i] * len(rows[k][form]["single_seed_gains"]), [1e3 * g for g in rows[k][form]["single_seed_gains"]], color=GRAY, s=10, zorder=2)
            ax.plot([i, i], [single[i], five[i]], color=color, linewidth=1.2, zorder=1)
        ax.scatter(x, single, color=color, s=30, marker="o", label="single seed, mean", zorder=3)
        ax.scatter(x, five, color=color, s=45, marker="D", label="five-seed average", zorder=3)
        ax.scatter(x, inf, color=color, s=45, marker="^", facecolors="white", label="G_inf from five seeds", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([CONFIG_TEXT[k].replace(" (", "\n(") for k in labels], fontsize=8)
        ax.set_ylabel("gain over the engine, nats x 10^-3")
        style(ax, label)
        ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "configurations.png", dpi=150)
    plt.close(fig)
    return "figures/configurations.png"


def write(out: Path) -> None:
    r = load(out)
    lines = ["# M6 checkpoint D: records", "",
             "*Rendered by `python -m scripts.q1_4.m6d --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, "
             "positive when the second model is better, with player-clustered 95% intervals. Validation fold only; every forecast's constant and "
             "weights are cross-fitted between the validation halves (§C3).*", ""]
    if "evaluate" in r and r["evaluate"].get("exploratory"):
        lines += [f"**Exploratory reading, not checkpoint D's evaluation.** {r['evaluate']['exploratory']}", ""]
    rows = []
    for k in RECORDS:
        if k in r:
            run, failed = r[k]["run"], [h["check"] for h in r[k]["hard"] if not h["ok"]]
            gpu = r[k].get("gpu_seconds", {}).get("total", "")
            rows.append([k, run["seconds"], run["memory"].get("peak_private_mb"), gpu, "; ".join(failed) or "none"])
    lines += ["## Stages", "", table(["stage", "seconds", "peak commit MB", "GPU meter total s", "failed checks"], rows), ""]
    if "fits" in r:
        f = r["fits"]
        rows = []
        for k, v in f["configs"].items():
            rows.append([k, CONFIG_TEXT[k], f"{v['seeds'][0]} to {v['seeds'][-1]}", f"{f['fit_seconds_by_config'][k]:.0f}"])
        lines += ["## Fits", "", table(["name", "configuration", "seeds", "training seconds in the stage's last run"], rows), "",
                  f"M6-P seeds 1 to 20 are checkpoint C's fits, reused by fingerprint ({len(f['reused_from_c'])} copied, none retrained). "
                  f"The last run trained {f['trained']} fits in {f['fit_seconds']:.0f} s; fits stored by an earlier, interrupted run count 0 here "
                  "and their seconds are in logs/fits.log.", ""]
    if "evaluate" not in r:
        (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    ev = r["evaluate"]
    c_path = Path("outputs/q1_4/m6/c/evaluate.json")
    c_fit = json.loads(c_path.read_text(encoding="utf-8"))["rules"]["C3.2 diminishing returns"] if c_path.exists() else None
    lines += [f"![seed curve]({curve_figure(out, ev, c_fit)})", "", f"![configurations]({config_figure(out, ev)})", ""]

    sc, curve = ev["seed_curve"], ev["curve"]
    rows = []
    for n in ev["sizes"]:
        e = curve[str(n)]
        rows.append([n, e["subsets"], ci(e["alone"]["mean_interval"]), k3(e["alone"]["sd"]), ci(e["blend"]["mean_interval"]), k3(e["blend"]["sd"]),
                     f"{e['blend']['nested']['log_loss']:.6f}", ci(e["blend"]["nested"]["thin"])])
    n_p = max(ev["sizes"])
    lines += [f"## D3.1 The seed curve through {n_p}", "", f"Subsets drawn by default_rng({ev['subset_key']}) from seeds 1 to {n_p}.", "",
              table(["seeds", "subsets", "alone, mean", "alone, SD", "blend, mean", "blend, SD", "blend, nested, log loss", "blend, nested, thin quarter"], rows), ""]
    if sc.get("fit"):
        lines += [table(["form", "G_inf", "b", f"left after {n_p} (b/{n_p})", "fit RMS"],
                        [[form, k3(sc["fit"][form]["g_inf"]), k3(sc["fit"][form]["b"]), k3(sc["fit"][form]["b"] / n_p), k3(sc["fit"][form]["residual_rms"])]
                         for form in ("alone", "blend")]), ""]
    if "c_forecast" in sc:
        rows = [[form, n, k3(v["forecast"]), k3(v["measured"]), k3(v["measured"] - v["forecast"])] for form in ("alone", "blend") for n, v in sc["c_forecast"][form].items()]
        lines += ["### Checkpoint C's fitted curve as a forecast", "", table(["form", "seeds", "C's curve", "measured", "measured minus forecast"], rows), "",
                  table(["form", "50 minus 20 seeds, nested, measured", "C's forecast b(1/20 - 1/50)"],
                        [[form, ci(v["measured"]), k3(v["forecast"])] for form, v in sc["increment_50_over_20"].items()]), ""]

    cf = ev["configs"]
    rows = []
    for k in cf["labels"]:
        for form in ("alone", "blend"):
            x = cf["rows"][k][form]
            g = np.array(x["single_seed_gains"])
            m = cf["matched_against_P"][k]
            rows.append([CONFIG_TEXT[k], form, k3(g.mean()), k3(g.std(ddof=1)) if len(g) > 1 else "", ci(x["average"]["against engine"]), ci(m[form]) if m else "",
                         k3(x["curve"]["g_inf"]) if x["curve"] else "", k3(x["curve"]["b"]) if x["curve"] else "", ci(x["average"]["thin"]),
                         "pass" if x["average"]["gates"]["passed"] else "FAIL"])
    lines += ["## D3.2 Configurations at matched size", "", "M6-P's row uses its seeds 1 to 5. G_inf and b are fitted to the means over every subset of the five seeds.", "",
              table(["configuration", "form", "single seed, mean", "single seed, SD", "five-seed average", "five-seed minus M6-P's", "G_inf", "b", "thin quarter, five-seed",
                     "gates"], rows), ""]
    lines += [table(["form", "ranking by single seed", "by five-seed average", "by G_inf"],
                    [[form, ", ".join(v["single seed"]), ", ".join(v["five seeds"]), ", ".join(v["extrapolated"])] for form, v in cf["ranks"].items()]), ""]
    lab = cf["labels"]
    lines += ["### Prediction diversity", "", "Correlation (lower triangle) and RMS difference x 10^3 (upper triangle) of the configurations' five-seed average effects; "
              "the diagonal is the mean correlation between single seeds of the configuration.", "",
              table(["", *lab], [[a, *[(f"{cf['within_config_seed_correlation'][a]:.4f}" if i == j else f"{cf['correlation'][i][j]:.4f}" if j < i else k3(cf["rms_difference"][i][j]))
                                       for j in range(len(lab))]] for i, a in enumerate(lab)]), ""]

    het = ev["heterogeneous"]
    rows = [[k, v["members"], ci(v["alone"]["against engine"]), ci(v["blend"]["against engine"]), f"{v['blend']['log_loss']:.6f}", ci(v["blend"]["thin"]),
             k3(het["ambiguity"][k])] for k, v in het["rows"].items()]
    lines += ["## D3.3 Heterogeneous against homogeneous", "", table(["ensemble", "members", "alone", "blend", "blend, log loss", "blend, thin quarter",
                                                                    "ambiguity, RMS member distance from the mean x 10^3"], rows), "",
              table(["comparison", "alone", "blend"], [[k, ci(v["alone"]), ci(v["blend"])] for k, v in het["comparisons"].items()]), ""]

    inc = ev["incremental"]
    rows = [[k, ci(v["added gain"]), ci(inc["increments"].get(k)) if k in inc["increments"] else "", f"{inc['holm'][k]['adjusted']:.3g}" if k in inc["holm"] else "",
             ("yes" if inc["holm"][k]["rejected"] else "no") if k in inc["holm"] else ""] for k, v in inc["added"].items()]
    lines += ["## D3.4 Incremental value over checkpoint C's candidate", "", "Each row adds one five-member average with its own cross-fitted weight to C's candidate.", "",
              table(["added", "gain over C's candidate", "minus the control's", "Holm-adjusted p, one-sided", "diversity adds more than seeds"], rows), ""]

    cands = ev["candidates"]
    mix = next(k for k in het["rows"] if k.startswith("Mix"))
    text = {"K1": f"M6-P seeds 1 to {cands['K1']['fits']}", "K2": mix, "K3": f"every fit, {cands['K3']['fits']} members",
            "K4": f"stacked: {cands['K4']['weights'] - 1} configuration averages"}
    refs = list(next(iter(cands.values()))["against references"])
    rows = [[k, text[k], v["fits"], v["weights"], f"{v['blend']['log_loss']:.6f}", ci(v["improvement"]), f"{v['holm']['adjusted']:.3g}",
             " / ".join(k3(h) for h in v["halves"]), ci(v["engine adds"]), "pass" if v["blend"]["gates"]["passed"] else "FAIL", f"{1e3 * v['rms_logodds_from_c']:.2f}",
             *[ci(v["against references"][x]) for x in refs], "yes" if v["qualifies"] else "no"] for k, v in cands.items()]
    lines += ["## D3.5 and D3.6 Candidates for export", "", "C's candidate, the reference: log loss " + f"{ev['reference_losses'][C_KEY]:.6f}.", "",
              table(["", "candidate", "fits", "weights", "log loss", "improvement over C's", "Holm p", "halves", "engine adds", "gates", "RMS log-odds from C's x 10^3",
                     *[f"against {x}" for x in refs], "qualifies"], rows), ""]
    if "selection" in ev:
        sel = ev["selection"]
        lines += [f"**Selected:** {sel['chosen'] + ' (' + text[sel['chosen']] + '), form ' + sel['form'] if sel['chosen'] else "none. Checkpoint C's candidate stays."}", ""]
    else:
        sel = ev["selection_exploratory"]
        lines += [f"**No selection** (exploratory). D3.6's rule applied as a description would choose {sel['chosen'] or 'none'}.", ""]
    for k, v in cands.items():
        w = v["blend"]["weights_whole_fold"]
        lines.append(f"- {k} weights on the whole fold, engine first: " + "; ".join(f"{s['value']:.3f}" for s in w))
    lines.append("")

    rows = []
    for name, h in ev["hypotheses"].items():
        if name.startswith("H-D1"):
            for form, v in h.items():
                rows.append([f"{name}, {form}", f"measured {ci(v['measured'])}, forecast {k3(v['forecast'])}", "refuted" if v["refuted"] else "not refuted"])
        else:
            rows.append([name, json.dumps({k: v for k, v in h.items() if k != "verdict"}), h["verdict"]])
    lines += ["## Hypotheses", "", table(["hypothesis", "evidence", "verdict"], rows), ""]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    write(Path(sys.argv[1]))
