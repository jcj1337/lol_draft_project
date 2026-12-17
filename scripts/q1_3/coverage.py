"""Recompute the coverage numbers of the Q1.3 brief from committed code (stage 1.3).

    python -m scripts.q1_3.coverage                                  # data/arrays -> outputs/q1_3/
    python -m scripts.q1_3.coverage --root <arrays> --out <dir> --selection <selection.json>

The brief measured, from scratch passes, how many games each player id has, how exposed and how
influential test players are under the primary split, how much servers share players and differ in
picks, how the two crawls' ids relate, and how much player clustering inflates variances
(docs/research/Q1.3.md §2.3, §3.4, §3.5, §9.1 and Appendix A). coverage.json and coverage.md
recompute those numbers with src/splits.py and src/evaluation.py. Exits with status 1 if a hard
check fails. Reads only the arrays, their manifest and the Q1.2 selection manifest, never
drafts.sqlite. "Crawled" means listed in `progress`, an audit field read for statistics only (D-012).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from scripts.p0.audit import table
from scripts.q1_3.splits import (SLOTS, check, crosstab, finish, mean, num, pct, provenance_lines, quantiles, ratio,
                                 run_lines, sources)
from src import dataset, evaluation, selection, splits
from src.selection import ROLES, TEAM
from src.splits import FOLD_KEY, TEST, TRAIN

READ = ("duration", "rowid", "player", "player_hash", "platform", "crawled_from", "patch", "blue_win", "champ",
        "progress_player")
FILES = ("src/splits.py", "src/selection.py", "src/dataset.py", "src/evaluation.py", "scripts/q1_3/splits.py",
         "scripts/q1_3/coverage.py")
DEGREE_EDGES = (1, 2, 5, 20, 100)
EXPOSURE_EDGES = (0, 1, 5, 20, 100)
HIGH_DEGREE = 100
LEVERAGE_QUANTILES = (0.5, 0.9, 0.99, 0.999)
LEVERAGE_ABOVE = (0.01, 0.1)
CELL_QUANTILES = (0.1, 0.5, 0.9)
CELL_UNDER = (100, 1_000)
ADC, SUPPORT = ROLES.index("adc"), ROLES.index("support")
# A cell's training games are counted over every (player slot, own champion slot, other champion slot)
# of one view, so both sides of the map share a table. The ally cell is the bot-lane pair, seen from
# the ADC in one view and from the support in the other.
CELLS = {
    "strength": [[(r, r, None), (r + TEAM, r + TEAM, None)] for r in range(TEAM)],
    "lane": [[(r, r, r + TEAM), (r + TEAM, r + TEAM, r)] for r in range(TEAM)],
    "ally_adc_support": [[(ADC, ADC, SUPPORT), (ADC + TEAM, ADC + TEAM, SUPPORT + TEAM)],
                         [(SUPPORT, SUPPORT, ADC), (SUPPORT + TEAM, SUPPORT + TEAM, ADC + TEAM)]],
}
POOLINGS = {"per_patch": True, "pooled": False}
BRIEF = {  # docs/research/Q1.3.md §2.3, §3.4, §3.5, §9.1 and Appendix A
    "ids": 7_384_496,
    "degree": {"1": 1_916_743, "20+": 1_349_478},
    "namespaces": {"diamond_plus": 3_359_662, "emerald": 4_024_834, "in_both": 0},
    "games_without_crawled_id": {"games": 3_739_538, "emerald": 3_739_492},
    "high_degree": {"ids": 220_335, "not_crawled": 89_818},
    "multi_server_ids": 3_939,
    "test_games_with_ten_unseen": 1,
    "lane_cell_median": 9_356,
    "inflation": {"outcome_centred_by_server": {"test": 1.10, "all": 1.35}, "rare_role": {"test": 1.05, "all": 1.23}},
}


def bands(edges: tuple[int, ...]) -> list[tuple[str, int, float]]:
    """(label, lo, hi) for each band [lo, hi) between edges, the last open above."""
    return [(f"{lo}+" if hi == np.inf else str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}", lo, hi)
            for lo, hi in zip(edges, edges[1:] + (np.inf,))]


def band_shares(x: np.ndarray, edges: tuple[int, ...]) -> dict:
    return {label: ratio(int(((x >= lo) & (x < hi)).sum()), x.size) for label, lo, hi in bands(edges)}


def distance(a: np.ndarray, b: np.ndarray) -> float | None:
    """Total variation distance between two count tables, as distributions."""
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum()) if a.sum() and b.sum() else None


def inflation(stat: np.ndarray, player: np.ndarray) -> dict | None:
    """The mean of a per-game statistic with its player-clustered standard error (Q1.3 §9.2)."""
    if not len(stat):
        return None
    e = evaluation.estimate(evaluation.mean(stat), player)
    return {"games": e.n, "mean": e.value, "se": e.se, "se_independent": e.se_independent, "inflation": e.inflation}


def coverage(root: Path, sel: dict) -> dict:
    t0 = time.time()
    codes = dataset.codes(root)
    n_patch, n_platform, n_source = len(codes["patch"]), len(codes["platform"]), len(codes["crawled_from"])
    keep = selection.mask(root)
    r, hard = sources(root, READ, sel, keep)
    player, champ = dataset.load("player", root), dataset.load("champ", root)
    n, n_ids = int(keep.sum()), len(dataset.load("player_hash", root))

    rowid = np.asarray(dataset.load("rowid", root))[keep]
    fold = splits.folds(rowid)
    half = splits.unit(rowid, FOLD_KEY) < 0.5
    del rowid
    train = fold == TRAIN
    platform, source, patch = (np.asarray(dataset.load(name, root))[keep] for name in ("platform", "crawled_from", "patch"))
    blue_win = np.asarray(dataset.load("blue_win", root))[keep]
    progress = np.asarray(dataset.load("progress_player", root, audit=True))
    crawled = np.zeros(n_ids, dtype=bool)
    crawled[progress[progress >= 0]] = True

    deg = np.zeros(n_ids, dtype=np.int64)
    train_deg = np.zeros(n_ids, dtype=np.int64)
    seen = np.zeros((n_platform, n_ids), dtype=bool)
    in_source = np.zeros((n_source, n_ids), dtype=bool)
    crawled_in_game = np.zeros(n, dtype=np.uint8)
    picks = np.zeros((n_platform, TEAM, 256), dtype=np.int64)
    half_picks = np.zeros((2, TEAM, 256), dtype=np.int64)
    for j in range(SLOTS):
        ids, c = np.asarray(player[:, j])[keep], np.asarray(champ[:, j])[keep]
        deg += np.bincount(ids, minlength=n_ids)
        train_deg += np.bincount(ids[train], minlength=n_ids)
        seen[platform, ids] = True
        in_source[source, ids] = True
        crawled_in_game += crawled[ids]
        picks[:, j % TEAM] += crosstab(platform, c, n_platform, 256)
        half_picks[:, j % TEAM] += crosstab(half, c, 2, 256)
    multi = seen.sum(axis=0) >= 2
    del seen, half
    multi_in_game = np.zeros(n, dtype=np.uint8)
    for j in range(SLOTS):
        multi_in_game += multi[np.asarray(player[:, j])[keep]]

    r["degree"] = {"ids": int((deg > 0).sum()), "crawled_ids": int(((deg > 0) & crawled).sum()),
                   "bands": [{"games": label, "ids": int(m.sum()), "crawled_ids": int((m & crawled).sum()),
                              "appearance_share": ratio(int(deg[m].sum()), SLOTS * n)}
                             for label, lo, hi in bands(DEGREE_EDGES) for m in [(deg >= lo) & (deg < hi)]]}
    no_crawled = crawled_in_game == 0
    r["namespaces"] = {
        "ids_per_source": {name: int(in_source[i].sum()) for i, name in enumerate(codes["crawled_from"])},
        "ids_in_more_than_one_source": int((in_source.sum(axis=0) >= 2).sum()),
        "games_without_crawled_id": int(no_crawled.sum()),
        "games_without_crawled_id_per_source": dict(zip(codes["crawled_from"], np.bincount(source[no_crawled], minlength=n_source).tolist())),
        "high_degree": HIGH_DEGREE, "high_degree_ids": int((deg >= HIGH_DEGREE).sum()),
        "high_degree_ids_not_crawled": int(((deg >= HIGH_DEGREE) & ~crawled).sum()),
    }
    del in_source, crawled_in_game, no_crawled, deg, crawled

    total = picks.sum(axis=0)
    servers = []
    for s, name in enumerate(codes["platform"]):
        m = platform == s
        g = int(m.sum())
        if g:
            servers.append({
                "platform": name, "games": g,
                "multi_server_appearance_share": ratio(int(multi_in_game[m].sum()), SLOTS * g),
                "games_with_multi_server_id": mean(multi_in_game[m] > 0),
                "pick_distance_from_rest": distance(picks[s], total - picks[s]),
                "source_shares": dict(zip(codes["crawled_from"], (np.bincount(source[m], minlength=n_source) / g).tolist())),
                "blue_win_rate": mean(blue_win[m]),
                "patch_shares": dict(zip(codes["patch"], (np.bincount(patch[m], minlength=n_patch) / g).tolist())),
            })
    r["regional"] = {"multi_server_ids": int(multi.sum()), "random_halves_pick_distance": distance(*half_picks),
                     "random_halves": "u(rowid, FOLD_KEY) < 0.5 against the rest", "servers": servers}
    del multi, multi_in_game, picks

    rows = np.flatnonzero(keep)
    train_rows, test_rows = rows[train], rows[fold == TEST]
    del rows
    pte = np.asarray(player[test_rows])
    exposure = train_deg[pte]
    unseen = (exposure == 0).sum(axis=1)
    r["exposure"] = {"by_id": band_shares(exposure, EXPOSURE_EDGES),
                     "unseen_per_test_game": {"mean": mean(unseen), "games": len(unseen), "games_with_none": int((unseen == 0).sum()),
                                              "share_with_none": mean(unseen == 0),
                                              "distribution": np.bincount(unseen, minlength=SLOTS + 1).tolist()}}
    del exposure, unseen, train_deg

    champ_sel = np.asarray(champ)[keep]
    rare = selection.rare_role(champ_sel, selection.role_counts(champ_sel))
    rare_blue, rare_red = rare[:, :TEAM].any(axis=1), rare[:, TEAM:].any(axis=1)
    del champ_sel, rare
    games = np.bincount(platform, minlength=n_platform)
    rate = np.bincount(platform, weights=blue_win, minlength=n_platform) / np.maximum(games, 1)
    proxies = {"outcome_centred_by_server": lambda: blue_win - rate[platform],
               "rare_role": lambda: (2.0 * blue_win - 1) * (rare_red.astype(np.float64) - rare_blue)}
    r["inflation"] = {name: {"test": inflation(f()[fold == TEST], pte)} for name, f in proxies.items()}

    patch_train, patch_test = patch[train], patch[fold == TEST]

    def counts(view: list[tuple], per_patch: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """For each test appearance in the view's slots: its id's training games in its cell, and the
        cell's training games."""
        n_cells = 256 * 256 * (n_patch if per_patch else 1)

        def cell(rows: np.ndarray, p: np.ndarray, own: int, other: int | None) -> np.ndarray:
            c = champ[rows, own].astype(np.int64) * 256
            if other is not None:
                c += champ[rows, other]
            return c * n_patch + p if per_patch else c

        size = np.zeros(n_cells, dtype=np.int64)
        keys = np.empty(len(view) * len(train_rows), dtype=np.int64)
        for i, (slot, own, other) in enumerate(view):
            c = cell(train_rows, patch_train, own, other)
            size += np.bincount(c, minlength=n_cells)
            keys[i * len(train_rows):(i + 1) * len(train_rows)] = player[train_rows, slot].astype(np.int64) * n_cells + c
        del c
        keys.sort()
        own_games, cell_games = [], []
        for slot, own, other in view:
            c = cell(test_rows, patch_test, own, other)
            k = pte[:, slot].astype(np.int64) * n_cells + c
            own_games.append(np.searchsorted(keys, k, "right") - np.searchsorted(keys, k, "left"))
            cell_games.append(size[c])
        return own_games, cell_games

    def describe(cells: str, per_patch: bool) -> dict:
        """Leverage w = own / cell over every test appearance in the cell type's slots (Q1.3 §2.3)."""
        views = CELLS[cells]
        own = np.empty((sum(map(len, views)), len(test_rows)), dtype=np.int32)
        size = np.empty_like(own)
        i = 0
        for view in views:
            for o, s in zip(*counts(view, per_patch)):
                own[i], size[i] = o, s
                i += 1
        w = own / np.maximum(size, 1)
        out = {"appearances": int(w.size),
               "leverage": {"mean": mean(w.ravel()), **(quantiles(w.ravel(), LEVERAGE_QUANTILES) or {}),
                            **{f"share_above_{t:g}": mean((w > t).ravel()) for t in LEVERAGE_ABOVE}}}
        del w
        out["own_games"] = {**band_shares(own, EXPOSURE_EDGES), "share_nonzero": mean((own > 0).ravel())}
        out["cell_games"] = {**(quantiles(size.ravel(), CELL_QUANTILES) or {}),
                             **{f"share_under_{t}": mean((size < t).ravel()) for t in CELL_UNDER}}
        return out

    r["cells"] = {pooling: {cells: describe(cells, per_patch) for cells in CELLS} for pooling, per_patch in POOLINGS.items()}
    del pte, train_rows, test_rows, patch_train, patch_test, fold, train

    all_ids = np.asarray(player)[keep]
    for name, f in proxies.items():
        r["inflation"][name]["all"] = inflation(f(), all_ids)
    del all_ids

    deg_bands = {x["games"]: x["ids"] for x in r["degree"]["bands"]}
    ns, lane = r["namespaces"], r["cells"]["pooled"]["lane"]
    rounded = {name: {where: None if v is None else round(v["inflation"], 2) for where, v in x.items()}
               for name, x in r["inflation"].items()}
    hard += [
        check("brief Appendix A: ids in the selection", r["degree"]["ids"], BRIEF["ids"]),
        check("brief Appendix A: ids with 1 game and with 20 or more",
              {"1": deg_bands["1"], "20+": deg_bands["20-99"] + deg_bands["100+"]}, BRIEF["degree"]),
        check("brief §3.5: ids in each crawl's games and in both",
              {**ns["ids_per_source"], "in_both": ns["ids_in_more_than_one_source"]}, BRIEF["namespaces"]),
        check("brief Appendix A: games with no crawled id, and those Emerald-crawled",
              {"games": ns["games_without_crawled_id"], "emerald": ns["games_without_crawled_id_per_source"].get("emerald")},
              BRIEF["games_without_crawled_id"]),
        check(f"brief §3.5: ids with {HIGH_DEGREE} or more games, and those not crawled",
              {"ids": ns["high_degree_ids"], "not_crawled": ns["high_degree_ids_not_crawled"]}, BRIEF["high_degree"]),
        check("brief §3.4: ids on more than one server", r["regional"]["multi_server_ids"], BRIEF["multi_server_ids"]),
        check("brief §2.3: test games with ten unseen ids", r["exposure"]["unseen_per_test_game"]["distribution"][SLOTS],
              BRIEF["test_games_with_ten_unseen"]),
        check("brief §2.3: median training games of a test appearance's pooled lane cell", lane["cell_games"].get("p50"),
              BRIEF["lane_cell_median"]),
        check("brief §9.1: variance inflation, rounded", rounded, BRIEF["inflation"]),
    ]
    r["hard"] = hard
    finish(r, t0, FILES)
    return r


def sci(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2e}"


def render(r: dict) -> str:
    dg, ex, ns, rg, cells = r["degree"], r["exposure"], r["namespaces"], r["regional"], r["cells"]
    u = ex["unseen_per_test_game"]
    sources_ = list(ns["ids_per_source"])
    last_patch = list(rg["servers"][0]["patch_shares"])[-1] if rg["servers"] else None
    strength = cells["pooled"]["strength"]["own_games"]
    lane = cells["pooled"]["lane"]
    lines = provenance_lines(r, "Q1.3 coverage", "python -m scripts.q1_3.coverage") + [
        "## Selected games per id (Appendix A)",
        "",
        f"{dg['ids']:,} ids appear in the selection, {dg['crawled_ids']:,} of them crawled.",
        "",
        table(["Selected games", "Ids", "Crawled ids", "Share of appearances"],
              [[x["games"], x["ids"], x["crawled_ids"], pct(x["appearance_share"], 1)] for x in dg["bands"]]),
        "",
        "## Exposure of test appearances under the primary split (§2.3)",
        "",
        table(["Training games", "Of the test player's id", "Of that id on the same champion in the same role"],
              [[label, pct(ex["by_id"][label], 1), pct(strength[label], 1)] for label in ex["by_id"]]),
        "",
        f"A test game has {num(u['mean'])} unseen ids on average. {u['games_with_none']:,} of {u['games']:,} test games "
        f"({pct(u['share_with_none'], 1)}) have none, and {u['distribution'][SLOTS]:,} have ten.",
        "",
        "## Leverage of test appearances (§2.3)",
        "",
        "Leverage is the id's share of the training games in the appearance's cell: the (role, champion) strength cell, "
        "the lane-matchup cell (role, champion, enemy laner's champion), and for ADC and support players the bot-lane "
        "ally cell (ADC champion, support champion). Each total counts both sides of the map.",
        "",
    ]
    for pooling, by_cell in cells.items():
        names = list(by_cell)
        stats = [("mean", "Mean"), ("p50", "Median"), ("p90", "90th percentile"), ("p99", "99th percentile"),
                 ("p99.9", "99.9th percentile"), ("max", "Max")]
        lines += [
            f"Leverage {pooling.replace('_', ' ')}:",
            "",
            table(["Leverage"] + names,
                  [[label] + [sci(by_cell[c]["leverage"].get(key)) for c in names] for key, label in stats]
                  + [[f"Share above {pct(t, 0)}"] + [pct(by_cell[c]["leverage"][f"share_above_{t:g}"], 3) for c in names]
                     for t in LEVERAGE_ABOVE]),
            "",
        ]
    lines += [
        f"Pooled lane-matchup cells: a test lane appearance's cell has a median of {num(lane['cell_games'].get('p50'), 0)} training "
        f"games (10th percentile {num(lane['cell_games'].get('p10'), 0)}, 90th {num(lane['cell_games'].get('p90'), 0)}). "
        f"{pct(lane['cell_games']['share_under_1000'], 1)} of test lane appearances fall in cells under 1,000 games and "
        f"{pct(lane['cell_games']['share_under_100'], 1)} under 100. {pct(lane['own_games']['share_nonzero'], 1)} of test players "
        "played that exact matchup on that champion in training.",
        "",
        "## Servers (§3.4)",
        "",
        f"{rg['multi_server_ids']:,} ids appear on more than one server. Pick distance is the total variation distance between "
        "the server's (role, champion) pick shares and those of all other servers. Between two random halves of the selection "
        f"({rg['random_halves']}) it is {num(rg['random_halves_pick_distance'], 4)}.",
        "",
        table(["Server", "Games", "Appearances by multi-server ids", "Games with any such id", "Pick distance from the rest"]
              + [f"{s}-crawled" for s in sources_] + ["Blue win rate", f"Games on {last_patch}"],
              [[x["platform"], x["games"], pct(x["multi_server_appearance_share"], 3), pct(x["games_with_multi_server_id"]),
                num(x["pick_distance_from_rest"], 3)] + [pct(x["source_shares"][s], 1) for s in sources_]
               + [pct(x["blue_win_rate"]), pct(x["patch_shares"][last_patch], 1)] for x in rg["servers"]]),
        "",
        "## Crawl id namespaces (§3.5)",
        "",
        table(["Quantity", "Value"],
              [[f"ids in {s}-crawled games", v] for s, v in ns["ids_per_source"].items()]
              + [["ids in more than one crawl's games", ns["ids_in_more_than_one_source"]],
                 ["games with no crawled id", ns["games_without_crawled_id"]]]
              + [[f"of which {s}-crawled", v] for s, v in ns["games_without_crawled_id_per_source"].items()]
              + [[f"ids with {ns['high_degree']} or more selected games", ns["high_degree_ids"]],
                 ["of which not crawled", ns["high_degree_ids_not_crawled"]]]),
        "",
        "## Variance inflation under player clustering (§9.1)",
        "",
        "Computed with `src.evaluation.estimate` on `src.evaluation.mean` of each statistic. The outcome is centred by the "
        "server's blue win rate over the selection. The rare-role statistic is `(2y - 1)(r_red - r_blue)`.",
        "",
        table(["Statistic", "Games", "Where", "Mean", "SE, clustered", "SE, independent", "Variance inflation"],
              [[name, v["games"], where, f"{v['mean']:.6f}", sci(v["se"]), sci(v["se_independent"]), num(v["inflation"], 3)]
               for name, x in r["inflation"].items() for where, v in x.items() if v is not None]),
        "",
        *run_lines(r),
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_3"))
    ap.add_argument("--selection", type=Path, default=Path("outputs/q1_2/selection.json"))
    args = ap.parse_args()
    r = coverage(args.root, json.loads(args.selection.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "coverage.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item()), encoding="utf-8")
    (args.out / "coverage.md").write_text(render(r), encoding="utf-8")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'coverage.md'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
