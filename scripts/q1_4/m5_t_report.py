"""The targeted study's report from its JSON records (scripts/q1_4/m5_t.py, m5_t_eval.py). It reads no data, refits nothing and
loads no fitted array, so every number in it is a stored one.

    python -m scripts.q1_4.m5_t_report [--out outputs/q1_4]

Writes <out>/m5/t/report.md and figures/*.png beside it (matplotlib, skipped when it is not installed). Differences are in
nats x 10^-3 per game: "A - B" is B's log loss minus A's, positive when A is better, with a player-clustered 95% interval.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from scripts.p0.audit import table
from scripts.q1_4.m5_report import AXIS, INK, MUTED, SERIES, STYLE

RECORDS = {"t_gates": "t1_gates", "t_penalty": "t2_penalty", "t_tune": "t3_tune", "t_control": "t4_control", "t_halves": "t5_halves",
           "t_evaluate": "t6_evaluate", "t_residuals": "t7_residuals", "t_export": "t8_export", "t_crosscheck": "t9_crosscheck"}
MODELS = ("LR3", "control", "M5.2F")
COLOR = dict(zip(MODELS, SERIES))
TITLE = {"LR3": "LR3 (incumbent)", "control": "Control (LR3, revised ridge)", "M5.2F": "M5.2F (hybrid)"}


def load(folder: Path) -> tuple[dict, dict]:
    stages, runs = {}, {}
    for stage, name in RECORDS.items():
        path = folder / f"{name}.json"
        if path.exists():
            r = json.loads(path.read_text(encoding="utf-8"))
            runs[name] = r
            if stage in r["stages"]:
                stages[stage] = r["stages"][stage]
    return stages, runs


def longest_minutes(ledger: Path, name: str) -> float | None:
    """The longest completed attempt of an experiment in the plan's ledger: its real cost, where a later attempt that
    replays stored fits is short."""
    path = ledger / f"{name}.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))
    spans = [(datetime.fromisoformat(a["finished_at"]) - datetime.fromisoformat(a["started_at"])).total_seconds() / 60
             for a in (r, *r.get("history", [])) if a.get("state") == "completed" and a.get("finished_at")]
    return max(spans, default=None)


def ci(e: dict | None, digits: int = 3) -> str:
    return "n/a" if e is None else f"{1e3 * e['value']:+.{digits}f} [{1e3 * e['low']:+.{digits}f}, {1e3 * e['high']:+.{digits}f}]"


def plain(e: dict | None, digits: int = 3) -> str:
    return "n/a" if e is None else f"{e['value']:.{digits}f} [{e['low']:.{digits}f}, {e['high']:.{digits}f}]"


def num(x, fmt: str = ".2f") -> str:
    return "n/a" if x is None else format(x, fmt)


def yes(ok: bool) -> str:
    return "pass" if ok else "**FAIL**"


def comparison(e: dict) -> list[str]:
    rows = []
    for name in ("baseline", "count_strength", "count_pairs", "pooled", "LR3", "LR3 (calibrated)", "control", "control (calibrated)", "M5.2F",
                 "M5.2F (calibrated)", "M5.2F (R = 0)", "M5.2F (L = 0)"):
        m = e["models"].get(name)
        if m is None:
            continue
        if "delta" not in m:
            rows.append([name, f"{m['validation_log_loss']:.6f}", "0"] + [""] * 5)
            continue
        rows.append([name, f"{m['validation_log_loss']:.6f}", ci(m["delta"], 2), f"{100 * m['accuracy']:.2f}%", f"{m['auc']:.4f}", f"{m['brier']:.6f}",
                     plain(m["calibration"]["slope"]), plain(m["calibration"]["intercept"])])
    return ["## Models on the validation fold", "",
            table(["Model", "Log loss", "Gain over the baseline", "Accuracy", "AUC", "Brier", "Calibration slope", "Calibration intercept"], rows), ""]


def rule(e: dict) -> list[str]:
    out = ["## The rule of §5.1", ""]
    rows = []
    for name in MODELS:
        g = e["gates"][name]
        rows.append([TITLE[name], *(yes(g["ok"][k]) for k in g["ok"]), plain(g["all_games"]["slope"]), plain(g["thin_quartile"]["slope"]), f"{g['largest_gap_points']:+.2f}"])
    out += [table(["Model", *e["gates"]["LR3"]["ok"], "Slope", "Thin-quartile slope", "Largest bin gap (points)"], rows), ""]
    out += [table(["Comparison", "Calibrated", "Raw", "Not worse"], [[k, ci(v), ci(e["paired"]["raw"][k]), "yes" if e["decision"]["not_worse"][k] else "no"]
                                                                      for k, v in e["paired"]["calibrated"].items()]), ""]
    s = e["structure"]
    c = s["correlation_between_halves"]
    out += [f"Shared structure is non-zero in {s['tables_with_L']} of 25 tables. In them L correlates between the half folds at {num(c['pooled'])} pooled and "
            f"{num(c['median'])} at the median table, so it is {'usable' if s['usable'] else 'not usable'} by the rule.", "",
            f"**{e['decision']['selected']}**: {e['decision']['why']}. {'; '.join(f'{k}: {v}' for k, v in e['decision']['challengers'].items())}.", ""]
    a = e["attribution"]
    out += ["## Where the gain comes from", "",
            table(["Part (calibrated)", "Difference"], [["Whole gain, M5.2F - LR3", ci(a["total"])], ["Revised regularization, control - LR3", ci(a["revised_regularization"])],
                                                        ["Shared structure, M5.2F - control", ci(a["shared_structure"])]]), "",
            table(["LR3 with M5.2F's tables put in (raw)", "Tables", "Against LR3"], [[k, v["tables"], ci(v)] for k, v in a["by_tables_raw"].items()]), "",
            table(["Baselines (raw)", "Difference"], [[k, ci(v)] for k, v in e["paired"]["raw"].items() if k not in e["paired"]["calibrated"]]), ""]
    for name, d in e["strata"]["definitions"].items():
        keys = [k for k in d["bins"][0] if k not in ("bin", "games")]
        out += [f"### By {name} (calibrated, simultaneous 95% intervals)", "", table(["Bin", "Games", *keys], [[b["bin"], f"{b['games']:,}", *(ci(b[k]) for k in keys)] for b in d["bins"]]), ""]
    return out


def search(st: dict, e: dict | None) -> list[str]:
    out = []
    if "t_penalty" in st:
        p = st["t_penalty"]
        out += ["## Residual penalties", "", f"{p['rule']} prediction kept (largest change of a penalty {100 * p['max_mu_change']:.2f}%). The cross-fitted penalty is "
                f"{p['median_mu_over_pooled']:.2f} times the pooled estimate at the median table.", "",
                table(["Table", "LR3's estimate", "Pooled estimate", "Cross-fitted residual penalty", "Shared part of the spread"],
                      [[g["group"], f"{g['lambda_eb']:,.0f}", f"{g['pooled_eb']:,.0f}", f"{g['mu_eb']:,.0f}", f"{100 * g['share']:.0f}%"] for g in p["groups"]]), ""]
    for stage, title in (("t_tune", "Search: M5.2F"), ("t_control", "Search: control")):
        if stage in st:
            t = st[stage]
            best = t["final"]["validation"]
            out += [f"## {title}", "", f"Selected `{t['selected']}`. Probe: early stopping {'adopted' if t['probe']['adopted_rule'] else 'not adopted'}. "
                    f"Flags: {'; '.join(t['flags']) or 'none'}.", "",
                    table(["Configuration", "Mode", "Passes", "Minutes", "Validation", "Worse than selected (x 10^-3)", "Tables with L"],
                          [[f"`{f['config']}`", f["mode"], f"{f['passes']:.0f}", f"{f['seconds'] / 60:.1f}", f"{f['validation']:.8f}", f"{1e3 * (f['validation'] - best):.4f}",
                            sum(k > 0 for k in f["ranks"])] for f in t["fits"]]), ""]
    if e:
        out += ["Selection optimism (configuration chosen on half the validation games, scored on the other): "
                + "; ".join(f"{k} {1e3 * v['optimism_mean']:.4f} x 10^-3 over {v['configurations']} configurations" for k, v in e["optimism"].items()) + ".", ""]
    return out


def equivalences(st: dict) -> list[str]:
    rows = []
    for stage, label in (("t_gates", "500k games, the pilot's penalties"), ("t_crosscheck", "8.0M games, random start")):
        if stage in st:
            q = st[stage]["equivalence"]
            label = f"{label}, k = {q['k']}"
            f = st[stage]["pilot"]["factorized"] if stage == "t_gates" else st[stage]["fit"]
            rows.append([label, f"{q['gap_per_game']:.1e}", f"{q['convex_form_minus_factorized_form_relative']:.1e}", f"{q['prediction']['max_probability_difference']:.1e}",
                         f"{q['prediction']['validation_loss_difference']:.1e}", f"{q['components']['shared L']['max_difference']:.1e}", f"{q['components']['residual R']['max_difference']:.1e}",
                         f"{100 * q['largest_rank_over_cap']:.0f}%", f"{st[stage]['convex']['passes']:.0f} / {f['passes']:.0f}", "pass" if all(c["ok"] for c in q["checks"]) else "**FAIL**"])
    if not rows:
        return []
    out = ["## Convex against factorized solver", "", table(["Comparison", "Objective gap per game", "Convex form at the factorized point (relative)", "Largest probability difference",
                                                             "Validation loss difference", "Largest L difference", "Largest R difference", "Largest rank over its cap", "Passes convex / factorized", "Checks"], rows), ""]
    if "t_gates" in st:
        g = st["t_gates"]
        out += ["At 500k games, with the control added:", "", table(["Comparison at 500k", "Raw", "Calibrated"], [[k, ci(v), ci(g["paired"]["calibrated"][k])] for k, v in g["paired"]["raw"].items()]), ""]
    return out


def cell_table(rows: list[dict], label: bool = False) -> str:
    return table((["Pair"] if label else ["Table", "Champions"]) + ["Games", "Pair effect", "Shared", "Residual", "s.e.", "Half A / B", "Residual, half A / B"],
                 [([r["label"]] if label else [r["table"], f"{r['row']}, {r['col']}"]) + [f"{r['games']:,}", f"{r['T']:+.3f}", f"{r['L']:+.3f}", f"{r['R']:+.3f}", f"{r['se']:.3f}",
                  f"{r['T_A']:+.3f} / {r['T_B']:+.3f}", f"{r['R_A']:+.3f} / {r['R_B']:+.3f}"] for r in rows])


def residuals(r: dict) -> list[str]:
    b = r["between_halves"]
    out = ["## Shared and residual parts", "", "The residual part is the table minus the shared part. Most of it lies along the shared part's own directions, because the fit takes a slice off each of them, "
           "so it is not a measure of what is special about a pair (see \"What the residual part is made of\").", "",
           table(["Between the half folds", "Pooled correlation", "Median table"], [[k, num(b[p]["pooled"]), num(b[p]["median"])] for p, k in
                                                                                    (("L", "Shared part"), ("R", "Residual part"), ("T", "Whole pair effect"))]), "",
           table(["Table", "Rank", "Rank in halves A / B", "Shared share of variance", "Shared", "Residual", "Whole"],
                 [[t["table"], t["rank"], f"{t['rank_A']} / {t['rank_B']}", f"{100 * t['shared_share_of_variance']:.0f}%", num(t["corr_L"]), num(t["corr_R"]), num(t["corr_T"])] for t in r["tables"]]), "",
           "Tables where both parts reach 0.7 between halves: " + (", ".join(r["tables_whose_split_is_stable"]) or "none") + ".", "",
           "### By games behind the pair", "",
           table(["Games", "Cells", "Share of games", "Pair effect (rms)", "Shared (rms)", "Residual (rms)", "Halves agree on the sign: whole", "shared", "residual"],
                 [[f"{s['from']:,}" + ("+" if s["to"] is None else f" to {s['to'] - 1:,.0f}"), f"{s['cells']:,}", f"{100 * s['games_share']:.1f}%",
                   *(num(s.get(f"rms_{p}"), ".4f") for p in ("T", "L", "R")), *("n/a" if s.get(f"halves_sign_agreement_{p}") is None else f"{100 * s[f'halves_sign_agreement_{p}']:.0f}%" for p in ("T", "L", "R"))]
                  for s in r["support"]]), "",
           "### Under neighbouring penalties", "",
           table(["Configuration", "Validation loss change (x 10^-3)", "Shared share of variance", "Shared (pooled corr.)", "Residual", "Whole"],
                 [[f"`{v['config']}`", f"{1e3 * v['validation_difference']:+.4f}", f"{100 * v['shared_share_of_variance']:.0f}%", num(v["L"]["pooled"]), num(v["R"]["pooled"]), num(v["T"]["pooled"], ".3f")]
                  for v in r["between_penalties"]]), "",
           f"The selected fit's shared share of variance is {100 * r['shared_share_of_variance']:.0f}%. The parts have opposite signs in cells holding {100 * r['disagreements']['share_of_games']:.0f}% of pair observations.", ""]
    for title, key, label in (("Named pairs", "examples", True), ("Syndra in the mid lane, most played opponents", "syndra", False), ("Largest shared effects", "general", False),
                              ("Largest residual effects", "exceptional", False), ("Largest residual effects by z", "exceptional_by_z", False)):
        if r[key]:
            out += [f"### {title}", "", cell_table(r[key], label), ""]
    if r["disagreements"]["largest"]:
        out += ["### Shared and residual parts that disagree most", "", cell_table(r["disagreements"]["largest"]), ""]
    u = r["unseen_pairs"]
    return out + [f"{u['cells']:,} pairs of champions seen in their roles were never played together or against each other. The shared part gives them an rms effect of {num(u['rms_L'], '.4f')} "
                  f"(largest {num(u['largest_L'], '.3f')}).", "", r["limits"], ""]


def specific(v: dict) -> list[str]:
    def against(w: dict) -> list[str]:
        return [ci(w["raw"]), ci(w["calibrated"])]
    return ["### What the residual part adds to the forecast (exploratory)", "",
            table(["Whole model - shared part only", "Raw", "Calibrated"], [["Full training fold", *against(v["whole_against_shared_only"])],
                                                                            *([f"Half {side}", *against(w)] for side, w in v["halves"].items())]), "",
            "A scale is the multiplier the validation games would give that part, with the other parts in the same fit: 1 is right-sized, 0 adds nothing to the rest.", "",
            table(["Games behind the pair", "Validation games with one", "Shared only + this band's residual part - shared only (raw)", "Scale of the shared part", "Scale of the residual part"],
                  [[f"{b['from']:,}" + ("+" if b["to"] is None else f" to {b['to'] - 1:,.0f}"), f"{b['games_with_such_a_pair']:,}", ci(b["specific_added"]), plain(b["scale_L"], 2), plain(b["scale_R"], 2)]
                   for b in v["bands"]]), "",
            f"The strengths' own scale is {plain(v['scale_strengths'])}.", ""]


def split_pieces(s: dict) -> list[str]:
    c, league = s["composition"], s["league"]
    out = ["### What the residual part is made of (exploratory)", "",
           "`python -m scripts.q1_4.m5_t_split` separates the residual part into its slice along the shared part's directions and the rest.", "",
           table(["Piece", "Share of the residual part's sum of squares", "Pooled correlation between halves"],
                 [["Slice along the shared directions", f"{100 * c['share_inside']:.0f}%", num(c["between_halves"]["inside"])], ["The rest", f"{100 * c['share_outside']:.0f}%", num(c["between_halves"]["outside"])],
                  ["Twice their product", f"{100 * c['share_cross']:.0f}%", ""]]), ""]
    if "validation" in s:
        v = s["validation"]
        out += [table(["Against the shared part only", "Raw", "Calibrated"], [[k, ci(e["raw"]), ci(e["calibrated"])] for k, e in v["against_shared_only"].items()]), ""]
    out += [table(["Pair", "Shared", "Slice", "The rest"], [[e["label"], f"{e['L']:+.3f}", f"{e['inside']:+.3f}", f"{e['outside']:+.3f}"] for e in c["examples"]]), "",
            "### League lookups", "", f"From the exported model, before its calibration slope. {league['note'].capitalize()}.", "",
            table(["Matchup", "Role combinations with 1,000 games", "Tables", "Effect for the first champion (its role against the other's)"],
                  [[k, len(rows), len({r["table"] for r in rows}), ", ".join(f"{r['role']} against {r['against']} {r['effect']:+.3f}" for r in rows)] for k, rows in league["duels"].items()]), ""]
    for who, rows in league["partners"].items():
        out += [table([f"{who} with", "Games", f"Share of {who}'s games", "Share of the partner's", "Pair effect", "Against the other partners", "Partner's strength"],
                      [[r["partner"], f"{r['games']:,}", f"{100 * r['share']:.0f}%", f"{100 * r['share_of_partner']:.0f}%", f"{r['effect']:+.3f}", f"{r['against_the_others']:+.3f}", f"{r['partner_strength']:+.3f}"] for r in rows]), ""]
    return out + [table(["Lane", "Best matchups, then worst"], [[k, ", ".join(f"{r['against']} {r['effect']:+.3f}" for r in rows)] for k, rows in league["lanes"].items()]), "",
                  f"A fresh Python process that loads the selected model uses {s['loaded_process_mb']['working_set_mb']} MB of physical memory.", ""]


def artifacts(x: dict) -> list[str]:
    rows = [[f"`{a['version']}`", f"{a['parity']:.1e}", f"{a['swap']:.1e}", f"{a['worst']['incremental']:.1e}", f"{a['size_mb']:.1f}", f"{a['load_ms']:.0f}", f"{a['arrays_in_memory_mb']:.0f}",
             f"{a['speed']['candidates']['median_ms']:.3f} ({a['speed']['candidates']['p95_ms']:.3f})", f"{a['speed']['all ten slots']['median_ms']:.2f}", f"{a['speed']['terms']['median_ms']:.3f}", yes(a["passed"])]
            for a in x["artifacts"].values()]
    return ["## Exported models", "", table(["Version", "Largest probability difference", "Swap error", "Incremental error", "MB", "Load ms", "Arrays in memory MB", "One slot ms, median (95th)", "Ten slots ms", "Terms ms", "Checks"], rows), "",
            f"The engine loads **{x['versions'][x['decision']['selected']]}** and falls back to {x['versions']['LR3']}.", ""]


def runs_table(runs: dict, ledger: Path) -> list[str]:
    rows, total = [], 0.0
    for name, r in runs.items():
        w, last = r["run"].get("watchdog") or {}, r["run"]["seconds_with_load"] / 60
        longest = max(longest_minutes(ledger, name) or 0.0, last)
        total += longest / 60
        peak = w.get("peak", {})
        rows.append([name, r["device_actual"], f"{longest:.1f}", f"{last:.1f}", f"{r['run']['memory'].get('peak_private_mb', 0):,}", f"{peak.get('private_working_set_mb', 0):,}",
                     f"{peak.get('gpu_dedicated_mb', 0):,}", f"{w.get('lowest_available_mb') or 0:,}", f"{w.get('complete_samples', 0)} / {w.get('complete_gpu_samples', 0)}",
                     f"{sum(h['ok'] for h in r['hard'])} of {len(r['hard'])}"])
    return ["## Runs", "", table(["Experiment", "Device", "Longest completed run, minutes", "Latest run, minutes", "Peak commit MB", "Peak working set MB", "Peak GPU MB", "Lowest free RAM MB", "Watchdog samples CPU / GPU", "Hard checks passed"], rows), "",
            f"The longest completed runs total {total:.2f} hours, loading included. Memory, samples and checks are the latest run's. A run whose fits are stored replays them.", ""]


def figures(st: dict, folder: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["Figures not drawn: matplotlib is not installed.", ""]
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    with matplotlib.rc_context(STYLE):
        if "t_evaluate" in st:
            e = st["t_evaluate"]
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
            for ax, name in zip(axes, MODELS):
                bins = e["models"][f"{name} (calibrated)"]["reliability"]
                x = [100 * b["mean_q"] for b in bins]
                y = [100 * (b["win_rate"] - b["mean_q"]) for b in bins]
                lo, hi = ([100 * (b["wilson"][i] - b["mean_q"]) for b in bins] for i in (0, 1))
                ax.axhline(0, color=AXIS, lw=1)
                for limit in (-1, 1):
                    ax.axhline(limit, color=MUTED, lw=1.2, ls=(0, (6, 4)))
                ax.vlines(x, lo, hi, color=COLOR[name], lw=1.5, alpha=0.6)
                ax.plot(x, y, "o", color=COLOR[name], ms=6, markeredgecolor="white", markeredgewidth=1)
                ax.set_title(TITLE[name])
                ax.set_xlabel("Forecast blue win probability (%)")
            axes[0].set_ylabel("Observed minus forecast (points)")
            axes[2].annotate("limit, 1 point", (1, 1), xycoords=("axes fraction", "data"), ha="right", va="bottom", color=MUTED, fontsize=8)
            fig.savefig(folder / "reliability.png", dpi=150)
            plt.close(fig)
            out += ["![Reliability after calibration](figures/reliability.png)", "", "*Observed minus forecast win rate in 20 equal bins of validation games, after calibration, with Wilson 95% intervals. The dashed lines are the gate.*", ""]
        if "t_evaluate" in st and "t_gates" in st:
            full, half = st["t_evaluate"]["paired"]["calibrated"], st["t_gates"]["paired"]["calibrated"]
            names = {"M5.2F - LR3": "Hybrid against LR3\n(whole gain)", "control - LR3": "Control against LR3\n(revised ridge)", "M5.2F - control": "Hybrid against control\n(shared structure)"}
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            ax.axvline(0, color=AXIS, lw=1)
            for k, (data, label, color, dy) in enumerate(((half, "500k games", SERIES[1], 0.14), (full, "8.0M games", SERIES[0], -0.14))):
                for i, key in enumerate(names):
                    v, y = data[key], 2 - i + dy
                    ax.hlines(y, 1e3 * v["low"], 1e3 * v["high"], color=color, lw=2)
                    ax.plot(1e3 * v["value"], y, "o" if k == 0 else "s", color=color, ms=8, markeredgecolor="white", markeredgewidth=1.5, label=label if i == 0 else None)
                    ax.annotate(f"{1e3 * v['value']:+.3f}", (1e3 * v["high"], y), textcoords="offset points", xytext=(6, 0), va="center", color=INK, fontsize=8)
            ax.set_yticks([2, 1, 0], list(names.values()))
            ax.set_xlabel("Validation log-loss gain, nats x 10$^{-3}$ per game (calibrated, 95% interval)")
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.12)
            ax.legend(loc="upper left", bbox_to_anchor=(0, 1.16), ncols=2)
            fig.savefig(folder / "gain.png", dpi=150)
            plt.close(fig)
            out += ["![Gains at 500k and at full scale](figures/gain.png)", "", "*Paired gains on the same validation games.*", ""]
        if "t_residuals" in st:
            rows = [s for s in st["t_residuals"]["support"] if s["cells"]]
            x = list(range(len(rows)))
            fig, ax = plt.subplots(figsize=(7.2, 3.0))
            for p, label, color, marker in (("L", "Shared", SERIES[0], "o"), ("R", "Residual", SERIES[1], "s")):
                y = [s[f"rms_{p}"] for s in rows]
                ax.plot(x, y, color=color, marker=marker, ms=8, markeredgecolor="white", markeredgewidth=1.5, label=label)
                ax.annotate(label, (x[-1], y[-1]), textcoords="offset points", xytext=(9, 0), va="center", color=INK, fontsize=9)
            ax.set_xticks(x, [f"{s['from']:,}+" if s["to"] is None else "0" if s["to"] == 1 else f"{s['from']:,} to {s['to'] - 1:,.0f}" for s in rows])
            ax.set_xlabel("Training games behind the pair")
            ax.set_ylabel("Size of the effect (rms log-odds)")
            ax.set_ylim(bottom=0)
            ax.margins(x=0.1)
            fig.savefig(folder / "support.png", dpi=150)
            plt.close(fig)
            out += ["![Shared and residual effects by support](figures/support.png)", "", "*Typical size of each part of a pair effect, by how often the pair was played.*", ""]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args()
    folder = args.out / "m5" / "t"
    st, runs = load(folder)
    e = st.get("t_evaluate")
    lines = ["# The targeted hybrid study: numbers", "", "Generated by `python -m scripts.q1_4.m5_t_report` from the JSON records in this folder. The reading of these numbers is in "
             "[`Q1.4_M5T.md`](../../../../docs/research/Q1.4_M5T.md). No test-fold outcome was read. \"A - B\" is in nats x 10^-3 per game, positive when A is better, with a player-clustered 95% interval.", ""]
    if e:
        lines += [f"{e['train_games']:,} training games, {e['validation_games']:,} validation games.", ""]
    lines += figures(st, folder / "figures")
    if e:
        lines += comparison(e) + rule(e)
    lines += search(st, e) + equivalences(st)
    if "t_residuals" in st:
        lines += residuals(st["t_residuals"])
        if "specific_value" in st["t_residuals"]:
            lines += specific(st["t_residuals"]["specific_value"])
        if (folder / "split.json").exists():
            lines += split_pieces(json.loads((folder / "split.json").read_text(encoding="utf-8")))
    if "t_export" in st:
        lines += artifacts(st["t_export"])
    lines += runs_table(runs, args.out / "m5" / "ledger" / "t")
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {folder / 'report.md'} from {sorted(runs)}")


if __name__ == "__main__":
    main()
