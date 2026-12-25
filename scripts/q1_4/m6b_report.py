"""Renders outputs/q1_4/m6/b/report.md and its figures from checkpoint B's records. Reads no data."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

BLUE, ORANGE, GRAY, INK, MUTED = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
KEPT = "multiplier on the engine's gain over the folds, training games"
ENGINE_SLOT = "the engine's pairwise model, one slot"
RECORDS = ("folds", "networks", "residual", "edge", "latency", "export", "beyond", "evaluate")


def ci(e: dict | None, scale: float = 1e3, digits: int = 3) -> str:
    if not e:
        return "not measured"
    return f"{scale * e['value']:.{digits}f} [{scale * e['low']:.{digits}f}, {scale * e['high']:.{digits}f}]"


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def load(out: Path) -> dict:
    return {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in RECORDS if (out / f"{k}.json").exists()}


def figures(out: Path, r: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    ev = r.get("evaluate")
    if ev:
        configs = list(ev["results"])
        fig, axes = plt.subplots(1, len(configs), figsize=(3.6 * len(configs), 3.4), squeeze=False)
        for ax, config in zip(axes[0], configs):
            res = ev["results"][config]
            for seed in res["seeds"]:
                c = seed["curve"]
                x = [p["epoch"] for p in c]
                ax.plot(x, [1e3 * p["train_gain"] for p in c], color=ORANGE, lw=2, alpha=0.85)
                ax.plot(x, [1e3 * p["validation_gain"] for p in c], color=BLUE, lw=2, alpha=0.85)
            ends = [s["curve"][-1] for s in res["seeds"]]
            x_end = ends[0]["epoch"]
            for key, label in (("train_gain", "training\nbatches"), ("validation_gain", "validation")):
                ax.annotate(label, (x_end, 1e3 * sum(e[key] for e in ends) / len(ends)), xytext=(6, 0), textcoords="offset points", color=INK, fontsize=8,
                            ha="left", va="center")
            ax.set_xlim(right=x_end * 1.32)
            if res["family"] != "R":
                ax.axhline(1e3 * (ev["engine_gain_over_baseline"]), color=GRAY, lw=1, ls="--")
                ax.annotate("engine, 8.0M games", (0, 1e3 * ev["engine_gain_over_baseline"]), xytext=(2, 3), textcoords="offset points", color=MUTED, fontsize=8)
            ax.set_title(textwrap.fill(config, 40), fontsize=8, color=INK)
            ax.set_xlabel("epoch", color=MUTED, fontsize=8)
            ax.set_ylabel("gain over its offset, nats x 1e-3", color=MUTED, fontsize=8)
            ax.tick_params(colors=MUTED, labelsize=8)
            ax.grid(color="#eeeeee", lw=0.8)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.suptitle("Final fits on all 8.0M training games, three seeds each (residual: gain over the engine)", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(out / "figures" / "curves.png", dpi=150)
        plt.close(fig)
        made.append("curves.png")
        rows = [(f"{c} (seed mean)", ev["results"][c]["seed_mean"]) for c in configs if ev["results"][c]["chosen"]]
        rows += [(n, e["against engine"]) for n, e in ev["ensembles"].items()]
        fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.0))
        for i, (name, e) in enumerate(rows):
            ax.plot([1e3 * e["low"], 1e3 * e["high"]], [i, i], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(1e3 * e["value"], i, "o", color=BLUE, ms=6)
        ax.axvline(0, color=GRAY, lw=1)
        ax.axvline(0.2, color=GRAY, lw=1, ls="--")
        ax.text(0.2, -0.7, " epsilon", color=MUTED, fontsize=8, va="center")
        ax.set_yticks(range(len(rows)), [n.split(", lr")[0] + (" (seed mean)" if "seed mean" in n else "") for n, _ in rows], fontsize=8, color=INK)
        ax.invert_yaxis()
        ax.set_xlabel("validation log-loss gain over the engine, nats x 1e-3, 95% player-clustered interval", color=MUTED, fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="x", color="#eeeeee", lw=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "figures" / "ensembles.png", dpi=150)
        plt.close(fig)
        made.append("ensembles.png")
    return made


def write(out: Path) -> None:
    r = load(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    made = figures(out, r)
    md = ["# M6 checkpoint B: records", "", "*Rendered by `python -m scripts.q1_4.m6b --stage report` from the records in this folder. Log-loss differences in nats x 10^-3, "
          "positive when the first model is better, with player-clustered 95% intervals. Validation fold only.*", ""]
    md += [f"![{m}](figures/{m})" for m in made] + [""]
    stage_rows = []
    for k in RECORDS:
        if k in r:
            run = r[k].get("run", {})
            failed = [h["check"] for h in r[k].get("hard", []) if not h["ok"]]
            stage_rows.append([k, run.get("seconds"), run.get("memory", {}).get("peak_private_mb"), run.get("memory", {}).get("peak_working_set_mb"),
                               (r[k].get("gpu_seconds") or {}).get("total", ""), ", ".join(failed) or "none"])
    computed = json.loads((out / "computed.json").read_text(encoding="utf-8")) if (out / "computed.json").exists() else {}
    for k in ("folds", "networks"):
        if k in computed:
            c = computed[k]
            stage_rows.append([f"{k}, the run that did the work", c["seconds"], c["memory"]["peak_private_mb"], c["memory"]["peak_working_set_mb"], c["gpu_meter_total_s"],
                               ", ".join(c["failed_checks"]) or "none"])
    md += ["## Stages", "", "A replay under the final code rewrites a stage's readings; the rows marked as the run that did the work come from computed.json.", "",
           table(["stage", "seconds", "peak commit MB", "peak working set MB", "GPU meter total s", "failed checks"], stage_rows), ""]
    if "gpu_meter" in computed:
        g = computed["gpu_meter"]
        md += [f"GPU meter, sessions reconstructed after a defect ({g['defect'][:60]}...): {g['total_process_seconds']:,.0f} s of process time against {g['limit_seconds']:,.0f}.", ""]
    if "config" in r.get("folds", {}):
        f = r["folds"]
        md += ["## Five-fold offsets", "", f"Configuration `{f['config']}`, fold key `{f['fold_key']}`.", ""]
        md += [table(["fold", "games", "LR3 seconds", "M5.2F passes", "M5.2F seconds", "validation loss"],
                     [[k, v["games"], round(v["lr3"].get("seconds") or 0), v["fit"]["passes"], round(v["fit"]["seconds"] or 0), f"{v['fit']['validation']:.6f}"] for k, v in f["folds"].items()]), ""]
        if "calibration" in f:
            md += [table(["games", "log loss", "multiplier on the draft part"] + [f"on {b}" for b in ("strength", "ally", "lane", "cross_role")],
                         [[k, f"{c['log_loss']:.6f}", f"{c['slope']['value']:.3f}", *(f"{c['blocks'][b]['value']:.3f}" for b in ("strength", "ally", "lane", "cross_role"))]
                          for k, c in f["calibration"].items()]), "",
                   f"The engine minus the mean of the folds on validation: {ci(f['engine - mean of folds'])}. Multiplier that training games put on the engine's gain over the folds: "
                   f"{f[KEPT]:.3f}.", ""]
    for stage in ("networks", "residual"):
        if stage in r:
            for family, x in r[stage]["families"].items():
                md += [f"## Search, {family}", "", f"Chosen: **{x['chosen']}**, development gain {1e3 * x['chosen_dev_gain']:.4f}.", ""]
                rows = []
                for step in x["steps"]:
                    for fit in step["fits"]:
                        rows.append([step["step"], fit["name"], f"{1e3 * fit['dev_gain']:.4f}", round(fit["seconds"])])
                    if "against the base network" in step:
                        a = step["against the base network"]
                        rows.append([step["step"], "larger minus base", f"{1e3 * a['difference']:.4f} (se {1e3 * a['se']:.4f})", "adopted" if a["adopted"] else "not adopted"])
                md += [table(["step", "fit", "gain over the offset on 500,000 development games", "seconds"], rows), ""]
    if "edge" in r:
        rows = [[f, t["name"], f"{1e3 * t['dev_gain']:.4f}", f"{1e3 * t['against the choice']:.4f} (se {1e3 * t['se']:.4f})", round(t["seconds"])]
                for f, x in r["edge"]["families"].items() for t in x["tries"]]
        md += ["## Edge check (exploratory)", "", table(["family", "fit", "development gain", "against the committed choice", "seconds"], rows), ""]
    if "evaluate" in r:
        ev = r["evaluate"]
        e = ev["engine"]
        md += ["## The engine", "", f"Calibrated log loss {e['log_loss']:.6f}, with its constant only {ev['engine_constant_only']:.6f}. Accuracy {e['accuracy']:.4f}, Brier {e['brier']:.6f}, AUC {e['auc']:.4f}. "
               f"Gates passed: {e['gates']['passed']}.", ""]
        md += ["## Final fits", ""]
        rows = []
        for config, x in ev["results"].items():
            for s in x["seeds"]:
                g = s["gates"]
                rows.append([s["name"].replace("final: ", ""), ci(s["against engine"]), ci(s["against engine, constant only"]), ci(s["thin"]), f"{s['multiplier']['value']:.3f}",
                             f"{s['log_loss']:.6f}", f"{s['accuracy']:.4f}", f"{s['brier']:.6f}", f"{s['auc']:.4f}", f"{g['all_games']['slope']['value']:.3f}",
                             ", ".join(k for k, v in g["ok"].items() if not v) or "all pass"])
        md += [table(["fit", "against engine, calibrated", "constant only", "thin quarter", "multiplier", "log loss", "accuracy", "Brier", "AUC", "slope", "failed gates"], rows), ""]
        rows = [[c, "yes" if x["chosen"] else "for the record", ci(x["seed_mean"]), ci(x["seed_mean_thin"]), f"{1e3 * x['seed_sd']:.3f}" if x["seed_sd"] is not None else "",
                 ", ".join(f"{v:.3f}" for v in x["seed_effect_correlation"]), ci(x["seed_average"]["against engine"]), f"{x['parameters']:,}", ", ".join(str(round(s)) for s in x["seconds"])]
                for c, x in ev["results"].items()]
        md += [table(["configuration", "chosen", "seed mean against engine", "thin quarter", "seed SD", "seed effect correlations", "three-seed average", "parameters", "seconds per seed"], rows), ""]
        md += ["## Rules of §B4", "", table(["configuration", "rule", "verdict", "details"],
                                              [[c, v["rule"], "**replaces**" if v["replaces"] else "does not replace", ", ".join(f"{k} {w}" for k, w in v.items() if k not in ("rule", "replaces"))]
                                               for c, v in ev["rules"].items()]), ""]
        md += ["## Ensembles", "", table(["ensemble", "against engine", "thin quarter", "weights"],
                                          [[n, ci(x["against engine"]), ci(x["thin"]), "; ".join(f"{k} {ci(w, 1, 3)}" for k, w in x["weights"].items())] for n, x in ev["ensembles"].items()]), ""]
        md += [table(["seed-averaged single", "against engine"], [[k, ci(x["against engine"])] for k, x in ev["singles_seed_averaged"].items()]), ""]
        if ev["leave_one_out"]:
            md += [table(["removed from all components", "loss increase"], [[k, ci(v)] for k, v in ev["leave_one_out"].items()]), ""]
        md += [table(["components", "correlation"], [[k, f"{v:.3f}"] for k, v in ev["component_correlation"].items()]), ""]
        for k, v in ev["contrasts"].items():
            md.append(f"- {k}: {ci(v) if 'value' in v else v}")
        md.append("")
    if "beyond" in r:
        md += ["## Effects beyond pairs", "", table(["network", "multiplier on the rest", "multiplier on its pair part", "gain of the rest", "share of variance", "steps"],
                                                    [[k, ci(v["multiplier_rest"], 1), ci(v["multiplier_pairs"], 1), ci(v["gain_of_rest"]), f"{v['share_of_variance']:.3f}", v["iterations"]]
                                                     for k, v in r["beyond"]["families"].items()]), ""]
    if "latency" in r:
        lat = r["latency"]
        md += ["## Scoring cost, numpy on one CPU thread", "", table(["configuration", "one slot, ms", "ten slots, ms", "as tables, one slot, ms", "parameters", "bytes"],
                                                                      [[c, f"{v['one slot']['median_ms']:.2f}", f"{v['ten slots']['median_ms']:.1f}",
                                                                        f"{v['tables']['median_ms']:.2f}" if "tables" in v else "", f"{v['parameters']:,}", f"{v.get('table_bytes_float32', v['parameter_bytes_float32']):,}"]
                                                                       for c, v in lat["networks"].items()]),
               "", f"The engine's model, one slot: {lat['numpy_one_thread'][ENGINE_SLOT]['median_ms']:.3f} ms.", ""]
    if "export" in r:
        x = r["export"]
        md += ["## M6-P as per-patch tables", "", f"Candidate `{x['exported']['version']}` ({x['exported']['bytes']:,} bytes), {x['exported']['status']}.", "",
               table(["fit", "parity, probability", "parity, log-odds", "antisymmetry"], [[n.replace("final: ", ""), f"{v['parity_max_probability']:.2e}", f"{v['parity_max_log_odds']:.2e}", f"{v['antisymmetry_max']:.1e}"]
                                                                                    for n, v in x["fits"].items()]), ""]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out / 'report.md'}")
