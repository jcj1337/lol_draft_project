"""Renders outputs/q1_4/m6/c/report.md and its learning curve from checkpoint C's records. Reads no data."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.q1_4.m6b_report import BLUE, INK, MUTED, ORANGE, ci, table

RECORDS = ("seeds", "evaluate", "export")
FORMS = (("alone", "seed average alone", BLUE), ("blend", "engine + seed average", ORANGE))


def load(out: Path) -> dict:
    return {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in RECORDS if (out / f"{k}.json").exists()}


def k3(x: float | None) -> str:
    return "" if x is None else f"{1e3 * x:.3f}"


def figure(out: Path, ev: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = [int(n) for n in ev["sizes"]]
    curve, rules = ev["curve"], ev["rules"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for form, label, color in FORMS:
        means = [1e3 * curve[str(n)][form]["mean"] for n in sizes]
        low = [1e3 * curve[str(n)][form]["mean_interval"]["low"] for n in sizes]
        high = [1e3 * curve[str(n)][form]["mean_interval"]["high"] for n in sizes]
        lo_s = [1e3 * curve[str(n)][form]["min"] for n in sizes]
        hi_s = [1e3 * curve[str(n)][form]["max"] for n in sizes]
        ax.fill_between(sizes, lo_s, hi_s, color=color, alpha=0.14, linewidth=0)
        ax.errorbar(sizes, means, yerr=[[m - lo for m, lo in zip(means, low)], [hi - m for m, hi in zip(means, high)]], color=color, linewidth=2,
                    marker="o", markersize=5, capsize=3, label=f"{label}: subset mean, 95% interval; band = subset range")
        d = (rules.get("C3.2 diminishing returns") or {}).get(form)
        if d:
            import numpy as np
            grid = np.linspace(1, max(sizes), 200)
            ax.plot(grid, 1e3 * (d["g_inf"] - d["b"] / grid), color=color, linewidth=1, linestyle=":")
        ax.annotate(label, (sizes[-1], means[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    refs = ev.get("references") or {}
    lines = [("engine", 0.0)]
    if "three-seed blend (B15)" in refs:
        three = curve["3"]["blend"]["nested"]["against engine"]["value"]
        lines += [("checkpoint B's 3-seed blend", three), ("checkpoint B's full ensemble", refs["B's full ensemble"]["against engine"]["value"])]
    for name, v in lines:
        ax.axhline(1e3 * v, color=MUTED, linewidth=1, linestyle="--")
        ax.annotate(name, (1, 1e3 * v), xytext=(2, 3), textcoords="offset points", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlim(0.9, max(sizes) * 1.9)
    ax.set_xlabel("M6-P seeds averaged (log scale)")
    ax.set_ylabel("gain over the engine, nats x 10^-3")
    ax.set_title("Ensemble size: validation gain over the engine (dotted: G_inf - b/N fit)", fontsize=10, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "ensemble_size.png", dpi=150)
    plt.close(fig)
    return "figures/ensemble_size.png"


def write(out: Path) -> None:
    r = load(out)
    lines = ["# M6 checkpoint C: records", "",
             "*Rendered by `python -m scripts.q1_4.m6c --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, "
             "positive when the first model is better, with player-clustered 95% intervals. Validation fold only; every forecast's constant and "
             "weights are cross-fitted between the validation halves (§B4).*", ""]
    rows = []
    for k in RECORDS:
        if k in r:
            run, failed = r[k]["run"], [h["check"] for h in r[k]["hard"] if not h["ok"]]
            gpu = r[k].get("gpu_seconds", {}).get("total", "")
            rows.append([k, run["seconds"], run["memory"].get("peak_private_mb"), gpu, "; ".join(failed) or "none"])
    lines += ["## Stages", "", table(["stage", "seconds", "peak commit MB", "GPU meter total s", "failed checks"], rows), ""]
    if "seeds" in r:
        s = r["seeds"]
        lines += [f"Seeds: {len(s['fits'])} fits of `{s['fits'][0].removeprefix('final: ')}`; {len(s['reused_from_b'])} reused from checkpoint B by "
                  f"fingerprint, {s['trained']} trained in {s['fit_seconds']:.0f} s.", ""]
    ev = r.get("evaluate")
    if ev:
        lines += [f"![ensemble size]({figure(out, ev)})", "",
                  f"The engine: calibrated log loss {ev['engine']['log_loss']:.6f}, with its constant only {ev['engine_constant_only']:.6f}.", "",
                  "## The ensemble-size curve", "",
                  f"Subsets drawn by default_rng({ev['subset_key']}); the interval is for the mean over a size's subsets, paired by game.", ""]
        rows = []
        for n in ev["sizes"]:
            c = ev["curve"][str(n)]
            rows.append([n, c["subsets"]] + [x for form, _, _ in FORMS for x in (ci(c[form]["mean_interval"]), k3(c[form]["sd"]),
                                                                                  f"{k3(c[form]['min'])} to {k3(c[form]['max'])}")])
        lines += [table(["seeds", "subsets", "alone, mean", "alone, SD", "alone, range", "blend, mean", "blend, SD", "blend, range"], rows), ""]
        rows = []
        for n in ev["sizes"]:
            for form, label, _ in FORMS:
                x = ev["curve"][str(n)][form]["nested"]
                w = "; ".join(f"{v['value']:.3f} [{v['low']:.3f}, {v['high']:.3f}]" for v in x["weights_whole_fold"])
                g = x["gates"]
                rows.append([f"1 to {n}", label, ci(x["against engine"]), ci(x["thin"]), f"{x['log_loss']:.6f}", f"{x['accuracy']:.4f}", f"{x['brier']:.6f}",
                             f"{x['auc']:.4f}", f"{g['all_games']['slope']['value']:.3f}", "all pass" if g["passed"] else ", ".join(k for k, v in g["ok"].items() if not v), w])
        lines += ["### The nested subsets, seeds 1 to N", "",
                  table(["seeds", "form", "against engine", "thin quarter", "log loss", "accuracy", "Brier", "AUC", "slope", "gates", "weights, whole fold (E, P)"], rows), ""]
        lines += ["### What the engine adds to the seed average", "",
                  table(["seeds", "alone minus blend, loss"], [[f"1 to {n}", ci(v)] for n, v in ev["complementary"].items()]), ""]
        sv = ev["seed_variability"]
        lines += ["### Seed variability", "",
                  f"Single seeds alone against the engine: mean {k3(sum(sv['single_seed_gains']) / len(sv['single_seed_gains']))}, SD {k3(sv['sd'])}, "
                  f"range {k3(sv['min'])} to {k3(sv['max'])}. Mean correlation of the seeds' effects {sv['effect_correlation_mean']:.4f}.", ""]
        lines += ["## Rules of §C3", ""]
        ru = ev["rules"]
        rows = [["C3.1 size", f"N* = {ru['C3.1 size']['n_star']}"]]
        if ru.get("C3.2 diminishing returns"):
            for form in ("blend", "alone"):
                d = ru["C3.2 diminishing returns"][form]
                rows.append([f"C3.2 diminishing returns, {form}", f"G_inf {k3(d['g_inf'])}, b {k3(d['b'])}, left after 20 seeds {k3(d['left_after_20'])}, "
                                                                  f"worth more seeds: {d['worth_more_seeds']}, fit RMS {k3(d['residual_rms'])}"])
        rows.append(["C3.3 blend or alone", f"engine adds {ci(ru['C3.3 blend or alone']['engine_adds'])}; form: {ru['C3.3 blend or alone']['form']}"])
        rows.append(["C3.4 gates, statistical part", str(ru["C3.4 gates (statistical part)"]["passed"])])
        rows.append(["C3.5 recommendation", f"against engine {ci(ru['C3.5 recommendation']['against engine'])}; recommended: {ru['C3.5 recommendation']['recommended']}"])
        if "C3.6 attention gap" in ru:
            rows.append(["C3.6 attention gap", f"attention adds {ci(ru['C3.6 attention gap']['attention adds'])}; priority: {ru['C3.6 attention gap']['priority']}"])
        lines += [table(["rule", "result"], rows), ""]
        if ev.get("references"):
            rows = []
            for name, x in ev["references"].items():
                rows.append([name, f"{x['log_loss']:.6f}", "; ".join(f"{k} {ci(v)}" for k, v in x.items() if isinstance(v, dict))])
            lines += ["## References", "", table(["model", "log loss", "paired differences"], rows), ""]
        if ev.get("hypotheses"):
            rows = []
            for name, x in ev["hypotheses"].items():
                if name == "forecast":
                    continue
                rows.append([name, "; ".join(f"{k} {ci(v)}" if isinstance(v, dict) else f"{k} {v}" for k, v in x.items())])
            f = ev["hypotheses"]["forecast"]
            rows.append(["forecast (C2)", f"alone at 20: forecast {k3(f['alone at 20']['forecast'])}, measured {k3(f['alone at 20']['measured'])}; "
                                         f"blend at 20: forecast {k3(f['blend at 20']['forecast'][0])} to {k3(f['blend at 20']['forecast'][1])}, "
                                         f"measured {k3(f['blend at 20']['measured'])}"])
            lines += ["## Hypotheses", "", table(["hypothesis", "result"], rows), ""]
    ex = r.get("export")
    if ex:
        c, w = ex["checks"], ex["weights"]
        lines += ["## The exported candidate", "",
                  f"`{ex['version']}` in `{ex['folder']}`, format {c['format']}, {c['folder_bytes']:,} bytes ({c['table_bytes']:,} of strength and pair tables). "
                  f"Seeds {ex['candidate']['seeds'][0].removeprefix('final: ')} to seed {len(ex['candidate']['seeds'])}, form {ex['candidate']['form']}. "
                  f"Weights fitted on all validation games: constant {w['c']:.6f}, engine {w['w_e']:.6f}, seed average {w['w_p']:.6f}. "
                  "outputs/models/index.json is unchanged.", "",
                  table(["check", "value"], [[h["check"].replace(f"artifact {ex['version']}: ", ""), h["value"]] for h in ex["hard"] if "artifact" in h["check"] or "export" in h["check"]]), "",
                  table(["scoring cost, one CPU thread", "median ms", "p95 ms"],
                        [[k, f"{v['median_ms']:.4f}", f"{v['p95_ms']:.4f}"] for k, v in c["speed"].items()]
                        + [["uncompressed: every seed's numpy network, one slot", f"{ex['uncompressed_one_slot_ms']['median_ms']:.2f}",
                            f"{ex['uncompressed_one_slot_ms']['p95_ms']:.2f}"]]), "",
                  f"The artifact on all validation games, with in-sample weights: log loss {ex['metrics']['log_loss']:.6f}, accuracy {ex['metrics']['accuracy']:.4f}, "
                  f"Brier {ex['metrics']['brier']:.6f}, AUC {ex['metrics']['auc']:.4f}. Against the stored GPU effects: largest log-odds difference "
                  f"{ex['metrics']['against_stored_gpu_effects']['max_abs_log_odds']:.2e}.", ""]
        if ex["compatibility"]:
            lines += [table(["artifact", "format", "own test vectors, largest probability difference"],
                            [[x["version"], x["format"], f"{x['self_check']:.2e}"] for x in ex["compatibility"]]), ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'report.md'}")
