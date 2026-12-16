"""Apply Q1's selection to the P0 arrays and write its manifest (stage 1.2).

    python -m scripts.q1_2.select                                  # data/arrays -> outputs/q1_2/
    python -m scripts.q1_2.select --root <arrays> --out <dir> --p0-audit <audit.json>

Writes selection.json and selection.md, which recompute every number in docs/research/Q1.2.md
(Appendix A defines each one). Exits with status 1 if a hard check fails. Reads only the arrays,
their manifest and the P0 audit, never drafts.sqlite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from scripts.p0.audit import FEASIBILITY, table
from scripts.p0.build import REPO, code_version, peak_memory_mb, sha256
from src import dataset, selection
from src.selection import FIELD_USE, INPUTS, MIN_DURATION, ROLES, SIDES, TARGET, TEAM

READ = ("champ", "platform", "patch", "blue_win", "duration", "region", "crawled_from", "game_creation", "version")
WALKTHROUGH_ROW, WALKTHROUGH_MATCH = 9481, "EUW1_8005117548"  # P0's walkthrough game (Q1.2 §9)
MASK_DEFINITION = "SHA-256 of one byte per P0 row in rowid order: 1 if the game is selected, else 0"
GPU_BUDGET = "The GPU budget is the record size against the 12 GB card, measured when stage 1.4 installs CUDA (D-014)."
RARE_THRESHOLDS = (0.10, 0.05, 0.02, 0.01)
FLEX_SHARE = 0.15
CELL_SIZES = (100, 1_000, 10_000)
THIN_CELL = 1_000
GROUPINGS = ("none", "platform", "patch", "platform x patch")
GAINS = (("platform", "none"), ("patch", "none"), ("platform x patch", "platform"))


def log_loss(group: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Mean log loss of forecasting each game by its group's own blue win rate, and the number of
    non-empty groups. 0 log 0 counts as 0, so a group that always or never wins costs nothing."""
    joint = np.bincount(group.astype(np.int64) * 2 + y, minlength=2 * (int(group.max()) + 1)).reshape(-1, 2)
    total, k = 0.0, 0
    for losses, wins in joint.tolist():
        n = losses + wins
        k += n > 0
        total -= sum(a * math.log(a / n) for a in (losses, wins) if a)
    return total / len(y), k


def select(root: Path, p0_audit: dict) -> dict:
    t0 = time.time()
    before = peak_memory_mb()
    g = selection.load(root)
    record_bytes = sum(a.nbytes for a in g)
    footprint = {"record_bytes": record_bytes, "record_mib": round(record_bytes / 2**20, 1), "seconds": round(time.time() - t0, 1),
                 "memory_before": before, "memory": peak_memory_mb(), "gpu": GPU_BUDGET}

    m = dataset.manifest(root)
    codes = m["codes"]
    n_all, n_sel = m["n_games"], len(g.blue_win)
    keep = selection.mask(root)
    p0 = {name: dataset.load(name, root) for name in READ}
    rule_field = next(name for name, use in FIELD_USE.items() if use == "rule")
    r: dict = {
        "p0": {"built_at": m["built_at"], "limit": m["limit"], "n_games": n_all, "source_sha256": m["source"]["sha256"],
               "code_git_head": m["code"]["git_head"], "arrays": {name: m["arrays"][name]["sha256"] for name in READ}},
        "rule": {"field": rule_field, "min_seconds": MIN_DURATION, "text": f"keep a game if {rule_field} >= {MIN_DURATION} s"},
        "inputs": list(INPUTS), "target": TARGET, "field_use": FIELD_USE,
        "mask_sha256": hashlib.sha256(keep.astype(np.uint8).tobytes()).hexdigest(),
        "mask_definition": MASK_DEFINITION,
    }

    def by_code(name: str, values: np.ndarray) -> np.ndarray:
        return np.bincount(values, minlength=len(codes[name]))

    def kept_and_removed(name: str, all_counts: np.ndarray, sel_counts: np.ndarray) -> list:
        return [{name: label, "all": int(a), "selected": int(s), "removed": int(a - s), "share_removed": round((a - s) / a, 6)}
                for label, a, s in zip(codes[name], all_counts, sel_counts) if a]

    patch_all, patch_sel = by_code("patch", p0["patch"]), by_code("patch", g.patch)
    platform_all, platform_sel = by_code("platform", p0["platform"]), by_code("platform", g.platform)
    source = np.asarray(p0["crawled_from"])
    hard = []

    def check(name, value, expected):
        hard.append({"check": name, "value": value, "expected": expected, "ok": value == expected})

    check("arrays whose SHA-256 differs from the P0 manifest",
          [name for name in READ if sha256(Path(root) / f"{name}.npy") != m["arrays"][name]["sha256"]], [])
    check("selected games", n_sel, FEASIBILITY["games_15min"])
    check("games per patch", dict(zip(codes["patch"], patch_all.tolist())), FEASIBILITY["games_per_patch"])
    check("selected games per platform", {name: int(c) for name, c in zip(codes["platform"], platform_sel) if c},
          {name: games for name, games, *_ in p0_audit["profile"]["blue_win_by_platform"]})
    r["hard"] = hard

    since = int(m["collector_meta"]["since"])
    r["counts"] = {
        "total": {"all": n_all, "selected": n_sel, "removed": n_all - n_sel, "share_removed": round((n_all - n_sel) / n_all, 6)},
        "per_patch": kept_and_removed("patch", patch_all, patch_sel),
        "per_platform": kept_and_removed("platform", platform_all, platform_sel),
        "per_region": {name: int(c) for name, c in zip(codes["region"], by_code("region", p0["region"][keep]))},
        "per_crawl_source": [{"crawled_from": name, "all": int(a), "selected": int(s)} for name, a, s in zip(
            codes["crawled_from"], by_code("crawled_from", source), by_code("crawled_from", source[keep]))],
        "selected_created_before_since": int((p0["game_creation"][keep] < since).sum()),
        "since": since,
    }

    minute = np.minimum(np.asarray(p0["duration"]) // 60, 20)
    by_minute = np.bincount(minute * 2 + np.asarray(p0["blue_win"]), minlength=42).reshape(-1, 2)
    del minute
    r["durations"] = [{"minute": str(i) if i < 20 else "20+", "games": int(lost + won), "blue_wins": int(won),
                       "blue_win_rate": round(won / (lost + won), 6) if lost + won else None}
                      for i, (lost, won) in enumerate(by_minute.tolist())]
    removed_win = np.asarray(p0["blue_win"])[~keep]
    r["side"] = {"selected_blue_win_rate": round(float(g.blue_win.mean()), 6),
                 "removed_blue_win_rate": round(float(removed_win.mean()), 6) if len(removed_win) else None}

    n_patch = len(codes["patch"])
    groups = {"none": np.zeros(n_sel, dtype=np.int64), "platform": g.platform, "patch": g.patch,
              "platform x patch": g.platform.astype(np.int64) * n_patch + g.patch}
    fits = {name: log_loss(groups.pop(name), g.blue_win) for name in GROUPINGS}
    r["baselines"] = {
        "n": n_sel,
        "rows": [{"grouping": name, "k": k, "log_loss": round(loss, 9), "bias_e3": round((k - 1) / (2 * n_sel) * 1e3, 5)}
                 for name, (loss, k) in fits.items()],
        "gains_e3": [{"grouping": a, "over": b, "gain": round((fits[b][0] - fits[a][0]) * 1e3, 5),
                      "bias_difference": round((fits[a][1] - fits[b][1]) / (2 * n_sel) * 1e3, 5)} for a, b in GAINS],
        "blue_win_by_patch": {name: round(float(g.blue_win[g.patch == p].mean()), 6)
                              for p, name in enumerate(codes["patch"]) if patch_sel[p]},
    }

    version_sel = np.bincount(p0["version"][keep], minlength=len(codes["version"]))
    builds = {name: [] for name in codes["patch"]}
    for v in np.argsort(-version_sel, kind="stable"):
        if version_sel[v]:
            patch = ".".join(codes["version"][v].split(".")[:2])
            builds[patch].append([codes["version"][v], int(version_sel[v]),
                                  round(int(version_sel[v]) / int(patch_sel[codes["patch"].index(patch)]), 6)])
    r["builds"] = builds

    counts = selection.role_counts(g.champ)
    per_patch = np.stack([selection.role_counts(g.champ[g.patch == p]) for p in range(n_patch)])
    picks = counts.sum(axis=0)
    picked = picks > 0
    share = counts / np.maximum(picks, 1)
    r["champions"] = {
        "picked": int(picked.sum()),
        "picked_on_every_patch": int((per_patch.sum(axis=1) > 0).all(axis=0).sum()),
        "cells": int((counts > 0).sum()), "possible_cells": len(ROLES) * int(picked.sum()),
        **{f"cells_with_at_least_{t}": int((counts >= t).sum()) for t in CELL_SIZES},
        f"share_of_picks_in_cells_under_{THIN_CELL}": round(float(counts[counts < THIN_CELL].sum() / counts.sum()), 6),
        "patch_cells": int((per_patch > 0).sum()),
        f"share_of_picks_in_patch_cells_under_{THIN_CELL}": round(float(per_patch[per_patch < THIN_CELL].sum() / per_patch.sum()), 6),
    }
    r["flex"] = {"min_share": FLEX_SHARE, "champions": int(((share >= FLEX_SHARE).sum(axis=0) >= 2).sum())}

    def rare_stats(rare: np.ndarray, blue_win: np.ndarray | None = None) -> dict:
        blue, red = rare[:, :TEAM].any(axis=1), rare[:, TEAM:].any(axis=1)
        out = {"share_of_picks": round(float(rare.mean()), 6), "share_of_games": round(float((blue | red).mean()), 6)}
        if blue_win is not None:
            one = blue ^ red
            out["games_with_exactly_one_rare_team"] = int(one.sum())
            out["rare_team_win_rate"] = round(float(((blue_win == 1) == blue)[one].mean()), 6) if one.any() else None
        return out

    r["rare_role"] = {"thresholds": [{"threshold": t, **rare_stats(selection.rare_role(g.champ, counts, t), g.blue_win)}
                                     for t in RARE_THRESHOLDS]}
    short = p0["champ"][~keep]
    r["rare_role"]["removed_games"] = {"threshold": selection.RARE_ROLE_SHARE, "games": len(short),
                                       **(rare_stats(selection.rare_role(short, counts)) if len(short) else {})}

    r["walkthrough"] = None
    if n_all > WALKTHROUGH_ROW:
        names = [name for _, name in codes["champion"]]
        selected = bool(keep[WALKTHROUGH_ROW])
        w = {"row": WALKTHROUGH_ROW, "match": WALKTHROUGH_MATCH, "selected": selected}
        if selected:
            pos = int(keep[:WALKTHROUGH_ROW].sum())
            draft, p = g.champ[pos], int(g.patch[pos])
            slots = []
            for k, c in enumerate(draft.tolist()):
                role = k % TEAM
                slots.append({
                    "side": SIDES[k // TEAM], "role": ROLES[role], "code": c, "champion": names[c],
                    "cell_games": int(counts[role, c]), "cell_games_on_patch": int(per_patch[p, role, c]),
                    "role_share": round(float(share[role, c]), 6),
                    "other_roles_above_1pct": {ROLES[o]: round(float(share[o, c]), 6)
                                               for o in np.argsort(-share[:, c], kind="stable") if o != role and share[o, c] > 0.01},
                })
            w |= {"selected_position": pos, "champ": draft.tolist(), "platform": codes["platform"][g.platform[pos]],
                  "patch": codes["patch"][p], "blue_win": int(g.blue_win[pos]), "slots": slots}
        r["walkthrough"] = w

    r["footprint"] = footprint
    files = ("src/selection.py", "scripts/q1_2/select.py", "src/dataset.py")
    r["run"] = {"seconds": round(time.time() - t0, 1), "memory": peak_memory_mb(),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__},
                "code": {**code_version(), "files": {f: sha256(REPO / f) for f in files}}}
    return r


def pct(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}%}"


def render(r: dict) -> str:
    p0, c, b, ch, rr, fp, run = r["p0"], r["counts"], r["baselines"], r["champions"], r["rare_role"], r["footprint"], r["run"]
    limited = "" if p0["limit"] is None else f", limited to the first {p0['limit']:,}"
    dirty = " with uncommitted changes" if run["code"]["git_dirty"] else ""
    removed = rr["removed_games"]
    lines = [
        "# Q1.2 selection manifest",
        "",
        f"Generated by `python -m scripts.q1_2.select` from the P0 build of {p0['built_at']} ({p0['n_games']:,} games{limited}). "
        f"Source SHA-256 `{p0['source_sha256'][:16]}...`. P0 build code at git `{(p0['code_git_head'] or '?')[:10]}`. "
        f"This code at git `{(run['code']['git_head'] or '?')[:10]}`{dirty}.",
        "",
        f"Selection mask SHA-256 `{r['mask_sha256']}`, the {r['mask_definition']}.",
        "",
        "## Hard checks",
        "",
        table(["Check", "Value", "Expected", "OK"],
              [[h["check"], h["value"], h["expected"], "yes" if h["ok"] else "NO"] for h in r["hard"]]),
        "",
        "## The rule and the fields",
        "",
        f"Rule: {r['rule']['text']}. Inputs: {', '.join(r['inputs'])}. Target: {r['target']}.",
        "",
        table(["Field", "Use in Q1"], [[name, use] for name, use in r["field_use"].items()]),
        "",
        "## Counts",
        "",
        table(["Quantity", "All", "Selected", "Removed", "Share removed"],
              [["total", c["total"]["all"], c["total"]["selected"], c["total"]["removed"], pct(c["total"]["share_removed"])]]),
        "",
        table(["Patch", "All", "Selected", "Removed", "Share removed"],
              [[x["patch"], x["all"], x["selected"], x["removed"], pct(x["share_removed"])] for x in c["per_patch"]]),
        "",
        table(["Platform", "All", "Selected", "Removed", "Share removed"],
              [[x["platform"], x["all"], x["selected"], x["removed"], pct(x["share_removed"])] for x in c["per_platform"]]),
        "",
        table(["Region", "Selected"], [[k, v] for k, v in c["per_region"].items()]),
        "",
        table(["Crawl source", "All", "Selected"], [[x["crawled_from"], x["all"], x["selected"]] for x in c["per_crawl_source"]]),
        "",
        f"Selected games created before the crawl's start time ({c['since']}): {c['selected_created_before_since']:,}.",
        "",
        "## Game length",
        "",
        "All games by the minute in which they ended, `duration // 60`, capped at 20:",
        "",
        table(["Minute", "Games", "Blue wins", "Blue win rate"],
              [[x["minute"], x["games"], x["blue_wins"], pct(x["blue_win_rate"], 1)] for x in r["durations"]]),
        "",
        f"Blue wins {pct(r['side']['selected_blue_win_rate'], 1)} of selected games and "
        f"{pct(r['side']['removed_blue_win_rate'], 1)} of removed games.",
        "",
        "## Baselines",
        "",
        f"In-sample mean log loss over the {b['n']:,} selected games, each game forecast by its group's own blue win rate. "
        "The in-sample bias is about `(k - 1) / 2n` nats for `k` groups.",
        "",
        table(["Grouping", "k", "Mean log loss", "Bias (x 1e-3)"],
              [[x["grouping"], x["k"], f"{x['log_loss']:.7f}", f"{x['bias_e3']:.4f}"] for x in b["rows"]]),
        "",
        table(["Grouping", "Over", "Gain (x 1e-3 nats)", "Bias difference (x 1e-3)"],
              [[x["grouping"], x["over"], f"{x['gain']:.4f}", f"{x['bias_difference']:.4f}"] for x in b["gains_e3"]]),
        "",
        table(["Patch", "Blue win rate"], [[k, pct(v)] for k, v in b["blue_win_by_patch"].items()]),
        "",
        "## Builds within a patch",
        "",
        table(["Patch", "Version", "Selected games", "Share of the patch"],
              [[patch, v, n, pct(s, 1)] for patch, vs in r["builds"].items() for v, n, s in vs]),
        "",
        "## Champions and roles",
        "",
        table(["Quantity", "Value"], [[k.replace("_", " "), pct(v, 3) if isinstance(v, float) else v] for k, v in ch.items()]
              + [[f"flex champions (two or more roles with at least {pct(r['flex']['min_share'], 0)} of picks)", r["flex"]["champions"]]]),
        "",
        "Rare-role picks, whose role holds under the threshold of the champion's picks in the selected games:",
        "",
        table(["Threshold", "Share of picks", "Games with at least one", "Win rate of the rare team, exactly one team rare"],
              [[pct(x["threshold"], 0), pct(x["share_of_picks"]), pct(x["share_of_games"], 1), pct(x["rare_team_win_rate"], 1)]
               for x in rr["thresholds"]]),
        "",
        f"Removed games ({removed['games']:,}), at {pct(removed['threshold'], 0)} with shares from the selected games: "
        + (f"{pct(removed['share_of_picks'])} of picks and {pct(removed['share_of_games'], 1)} of games are rare-role."
           if "share_of_picks" in removed else "none."),
        "",
        "## Walkthrough",
        "",
    ]
    w = r["walkthrough"]
    if w is None:
        lines += ["Not applicable: this build has fewer rows than the walkthrough game's.", ""]
    elif not w["selected"]:
        lines += [f"Row {w['row']:,} ({w['match']}) is not selected.", ""]
    else:
        lines += [
            f"Row {w['row']:,}, match {w['match']}, is selected game {w['selected_position']:,} (from 0). "
            f"Context ({w['platform']}, {w['patch']}), blue_win {w['blue_win']}, champ `{w['champ']}`.",
            "",
            table(["Slot", "Champion", "Cell games", f"On {w['patch']}", "Role share", "Other roles above 1%"],
                  [[f"{s['side']} {s['role']}", s["champion"], s["cell_games"], s["cell_games_on_patch"], pct(s["role_share"], 1),
                    ", ".join(f"{k} {pct(v, 1)}" for k, v in s["other_roles_above_1pct"].items()) or "none"] for s in w["slots"]]),
            "",
        ]
    lines += [
        "## Footprint",
        "",
        f"The record ({', '.join(r['inputs'] + [r['target']])} of the selected games) takes {fp['record_bytes']:,} bytes, "
        f"{fp['record_mib']} MiB. Loading it took {fp['seconds']} s. Peak memory was {fp['memory_before']} before loading "
        f"and {fp['memory']} after. {fp['gpu']}",
        "",
        f"The whole run took {run['seconds']} s. Peak memory: {run['memory']}. Python {run['environment']['python']}, "
        f"numpy {run['environment']['numpy']}.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_2"))
    ap.add_argument("--p0-audit", type=Path, default=Path("outputs/p0/audit.json"))
    args = ap.parse_args()
    r = select(args.root, json.loads(args.p0_audit.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item()), encoding="utf-8")
    (args.out / "selection.md").write_text(render(r), encoding="utf-8")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'selection.md'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
