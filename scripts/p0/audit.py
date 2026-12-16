"""Audit the P0 arrays: validation checks, reproductions of the feasibility counts, and a profile.

    python -m scripts.p0.audit                              # data/arrays -> outputs/p0/
    python -m scripts.p0.audit --root <arrays> --out <dir>

Writes audit.md and audit.json. Exits with status 1 if a hard check fails. Reads only the
arrays and their manifest, never drafts.sqlite.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.p0.build import peak_memory_mb
from src.dataset import ROOT, load, manifest

# Feasibility study §3.1, §3.6 and §3.2, measured with 32-bit player hashes.
FEASIBILITY = {
    "games": 11_615_690,
    "games_15min": 11_450_376,
    "games_per_patch": {"16.19": 3_304_169, "16.20": 3_356_418, "16.21": 2_751_418, "16.22": 1_900_161, "16.23": 303_524},
    "players_32bit": 7_378_095,
    "crawled_with_games_32bit": 440_237,
    "blue_win": 0.5028,
}
MERGE_BOUNDARY = 7_814_793  # last rowid before the Emerald merge
BLOCK = 1_000_000
DAY = 86_400
RANK_BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 7), (8, 10)]


def week_start(t: np.ndarray) -> np.ndarray:
    """Unix seconds to the day number (days since 1970-01-01) of that week's Monday."""
    days = t // DAY
    return days - (days + 3) % 7  # 1970-01-01 was a Thursday


def day_label(day: int) -> str:
    return datetime.fromtimestamp(int(day) * DAY, timezone.utc).strftime("%Y-%m-%d")


def audit(root: Path) -> dict:
    t0 = time.time()
    m = manifest(root)
    codes = m["codes"]
    full = m["limit"] is None
    n, n_players = m["n_games"], m["n_players"]
    f = {name: load(name, root) for name in (
        "patch", "platform", "region", "crawled_from", "game_creation", "duration", "blue_win",
        "n_diamond_plus", "n_emerald", "collected_at", "rowid", "player")}
    audit_f = {name: load(name, root, audit=True) for name in (
        "roster_hash", "roster_platform", "roster_seen_at", "progress_hash", "progress_player",
        "progress_platform", "progress_crawled_until")}
    diamond = np.asarray(f["crawled_from"]) == codes["crawled_from"].index("diamond_plus")
    since = int(m["collector_meta"]["since"])
    r: dict = {"manifest": {k: m[k] for k in ("built_at", "limit", "n_games", "n_players", "source", "code")}}

    # Hard checks: a failure stops the stage.
    hard = []

    def check(name, value, expected):
        hard.append({"check": name, "value": value, "expected": expected, "ok": value == expected})

    if full:
        check("games", n, FEASIBILITY["games"])
        check("games of at least 15 minutes", int((np.asarray(f["duration"]) >= 900).sum()), FEASIBILITY["games_15min"])
        per_patch = np.bincount(f["patch"], minlength=len(codes["patch"]))
        check("games per patch", dict(zip(codes["patch"], per_patch.tolist())), FEASIBILITY["games_per_patch"])
    for k in ("dup_player_in_game", "dup_champion_in_game", "banned_and_picked", "ban_list_not_5"):
        check(k, m["checks"][k], 0)
    pre_merge = np.asarray(f["rowid"]) <= MERGE_BOUNDARY
    no_emerald = np.asarray(f["n_emerald"]) == -1
    check("rows breaking the merge boundary", int(((pre_merge != diamond) | (diamond != no_emerald)).sum()), 0)
    r["hard"] = hard

    # Soft checks: counted and explained, not fatal.
    platform, region = np.asarray(f["platform"]), np.asarray(f["region"])
    pairs = np.unique(platform.astype(np.int64) * 256 + region)
    creation = np.asarray(f["game_creation"])
    n_dp, n_em = np.asarray(f["n_diamond_plus"]).astype(np.int64), np.asarray(f["n_emerald"]).astype(np.int64)
    roster_hash, progress_hash = np.asarray(audit_f["roster_hash"]), np.asarray(audit_f["progress_hash"])
    progress_platform = np.asarray(audit_f["progress_platform"])
    seen_at = dict(zip(zip(np.asarray(audit_f["roster_platform"]).tolist(), roster_hash.tolist()),
                       np.asarray(audit_f["roster_seen_at"]).tolist()))
    p_seen = np.array([seen_at.get(key, -1) for key in zip(progress_platform.tolist(), progress_hash.tolist())])
    r["soft"] = {
        **{k: m["checks"][k] for k in ("patch_not_version_prefix", "champion_name_conflicts", "puuid_not_78_chars",
                                       "hash64_collisions")},
        "platforms_with_two_regions": int(len(pairs) - len(np.unique(pairs // 256))),
        "created_before_since": int((creation < since).sum()),
        "earliest_minutes_before_since": round(max(0, since - int(creation.min())) / 60, 1),
        "ended_after_stored": int((creation + np.asarray(f["duration"]) > np.asarray(f["collected_at"])).sum()),
        "rank_count_out_of_range": int(((n_dp < 0) | (n_dp > 10) | (n_em < -1) | (n_em > 10)
                                        | (n_dp + np.maximum(n_em, 0) > 10)).sum()),
        "crawled_players_not_in_roster": int((p_seen < 0).sum()),
        "roster_players_on_two_platforms": int(len(roster_hash) - len(np.unique(roster_hash))),
    }

    # Per-player counts, block by block: games, and whether the player is in any Diamond+-crawled game.
    games = np.zeros(n_players, dtype=np.int64)
    games_15min = np.zeros(n_players, dtype=np.int64)  # the feasibility study counted players in these games only
    long_game = np.asarray(f["duration"]) >= 900
    in_diamond_game = np.zeros(n_players, dtype=bool)
    progress_player = np.asarray(audit_f["progress_player"])
    crawled_until = np.asarray(audit_f["progress_crawled_until"])
    window_end = np.full(n_players, -1, dtype=np.int64)
    windowed = (progress_player >= 0) & (crawled_until >= 0)
    np.maximum.at(window_end, progress_player[windowed], crawled_until[windowed])
    inside = after = 0
    for start in range(0, n, BLOCK):
        pl = np.asarray(f["player"][start:start + BLOCK])
        games += np.bincount(pl.ravel(), minlength=n_players)
        games_15min += np.bincount(pl[long_game[start:start + BLOCK]].ravel(), minlength=n_players)
        in_diamond_game[pl[diamond[start:start + BLOCK]].ravel()] = True
        end = window_end[pl]
        t = creation[start:start + BLOCK, None]
        inside += int(((end >= 0) & (t <= end)).sum())
        after += int(((end >= 0) & (t > end)).sum())
    crawled = np.zeros(n_players, dtype=bool)
    crawled[progress_player[progress_player >= 0]] = True

    # Reproductions. The feasibility study counted players in games of at least 15 minutes, with
    # 32-bit hashes: collisions merge players, and a crawled player with no such game is counted
    # whenever their hash equals any player's.
    p = int((games_15min > 0).sum())
    expected_32bit = p - p * (p - 1) / 2 / 2**32
    sd_32bit = math.sqrt(p * (p - 1) / 2 / 2**32)
    n_crawled_with_games = int((crawled & (games_15min > 0)).sum())
    n_crawled_without = int(len(np.unique(progress_hash))) - n_crawled_with_games
    false_matches = n_crawled_without * p / 2**32
    wins = np.asarray(f["blue_win"]).astype(np.float64)
    blue = wins[long_game].mean()  # like the feasibility study, over games of at least 15 minutes
    r["reproductions"] = None if not full else {
        "players": {"value": p, "all_games": n_players, "predicted_32bit_count": round(expected_32bit), "feasibility_32bit": FEASIBILITY["players_32bit"],
                    "z": round((FEASIBILITY["players_32bit"] - expected_32bit) / sd_32bit, 2)},
        "crawled_players_with_games": {"value": n_crawled_with_games, "predicted_32bit_count": round(n_crawled_with_games + false_matches),
                                       "feasibility_32bit": FEASIBILITY["crawled_with_games_32bit"]},
        "blue_win_rate": {"value": round(blue, 5), "ci95": round(1.96 * math.sqrt(blue * (1 - blue) / long_game.sum()), 5),
                          "feasibility": FEASIBILITY["blue_win"]},
    }

    # Profile: descriptive only.
    weeks = week_start(creation)
    w0 = int(weeks.min())
    n_weeks = int(weeks.max() - w0) // 7 + 1
    by_week = np.bincount((weeks - w0) // 7 * 2 + (~diamond), minlength=2 * n_weeks).reshape(-1, 2)
    region_counts = np.bincount(region.astype(np.int64) * 2 + (~diamond), minlength=2 * len(codes["region"])).reshape(-1, 2)
    rank_rows = []
    for lo, hi in RANK_BUCKETS:
        in_bucket = (n_dp >= lo) & (n_dp <= hi)
        rank_rows.append([f"{lo}" if lo == hi else f"{lo}-{hi}", int((in_bucket & diamond).sum()), int((in_bucket & ~diamond).sum())])
    appearances = games.sum()
    q = lambda x: [int(v) for v in np.percentile(x, [50, 90, 99])] if len(x) else []
    other = (~crawled) & (games > 0)
    r["profile"] = {
        "games_per_week": [[day_label(w0 + 7 * i), int(a), int(b)] for i, (a, b) in enumerate(by_week)],
        "games_per_region": [[codes["region"][i], int(a), int(b)] for i, (a, b) in enumerate(region_counts)],
        "rank_mix_diagnostic": rank_rows,
        "players": {
            "total": n_players,
            "crawled_with_games": int(crawled.sum()),
            "crawled_share_of_appearances": round(float(games[crawled].sum() / appearances), 4),
            "games_per_crawled_player_p50_p90_p99": q(games[crawled]),
            "games_per_other_player_p50_p90_p99": q(games[other]),
            "only_in_emerald_crawled_games": int(((games > 0) & ~in_diamond_game).sum()),
        },
        "skipped_reasons": m["skipped_reasons"],
        "blue_win_by_platform": [],
    }
    for k, name in enumerate(codes["platform"]):
        mask = (platform == k) & long_game
        g = int(mask.sum())
        if g:
            rate = float(wins[mask].mean())
            r["profile"]["blue_win_by_platform"].append([name, g, round(rate, 4), round(1.96 * math.sqrt(rate * (1 - rate) / g), 4)])

    # Coverage of crawled players' histories: descriptive only. The statistical test of completeness is Q3's (D-019).
    final_refresh = {plat: int(v) for key, v in m["collector_meta"].items() if key.startswith("roster_refreshed:")
                     for plat in [key.split(":", 1)[1]]}
    refresh_of = np.array([final_refresh.get(name, -1) for name in codes["platform"]], dtype=np.int64)
    p_refresh = refresh_of[progress_platform]
    has_window = crawled_until >= 0
    end_weeks = week_start(crawled_until[has_window])
    ew0 = int(end_weeks.min()) if len(end_weeks) else 0
    r["coverage"] = {
        "crawled_players": len(progress_hash),
        "crawled_players_without_window": int((~has_window).sum()),
        "window_end_per_week": [[day_label(ew0 + 7 * i), int(c)] for i, c in enumerate(np.bincount((end_weeks - ew0) // 7))],
        "last_crawl_over_2_days_before_final_refresh": int((has_window & (p_refresh - crawled_until > 2 * DAY)).sum()),
        "last_crawl_over_7_days_before_final_refresh": int((has_window & (p_refresh - crawled_until > 7 * DAY)).sum()),
        "off_ladder_at_final_refresh": int(((p_seen >= 0) & (p_seen < p_refresh)).sum()),
        "crawled_appearances_inside_window": inside,
        "crawled_appearances_after_window": after,
    }
    r["run"] = {"seconds": round(time.time() - t0), "memory": peak_memory_mb()}
    return r


def table(headers: list[str], rows: list[list]) -> str:
    fmt = lambda v: f"{v:,}" if isinstance(v, int) else str(v)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows])


def reproductions(rep: dict) -> list[str]:
    players, crawled, blue = rep["players"], rep["crawled_players_with_games"], rep["blue_win_rate"]
    return [
        table(["Quantity", "This build", "Prediction for 32-bit ids", "Feasibility"], [
            ["players in games of 15+ minutes", players["value"], players["predicted_32bit_count"], players["feasibility_32bit"]],
            ["crawled players with a 15+ minute game", crawled["value"], crawled["predicted_32bit_count"], crawled["feasibility_32bit"]],
            ["blue-side win rate, 15+ minute games", f"{blue['value']:.2%} ± {blue['ci95']:.2%}", "", f"{blue['feasibility']:.2%}"],
        ]),
        "",
        f"The feasibility study counted players in games of at least 15 minutes, with 32-bit hashes. Its count is "
        f"{players['z']} standard deviations from what 32-bit hashing of this build's players predicts. "
        f"Counting every game gives {players['all_games']:,} players.",
        "",
    ]


def render(r: dict) -> str:
    mf, prof, cov = r["manifest"], r["profile"], r["coverage"]
    limited = "" if mf["limit"] is None else f", limited to the first {mf['limit']:,}"
    dirty = " with uncommitted changes" if mf["code"]["git_dirty"] else ""
    return "\n".join([
        "# P0 audit",
        "",
        f"Generated by `python -m scripts.p0.audit` from the build of {mf['built_at']} ({mf['n_games']:,} games{limited}). "
        f"Source SHA-256 `{mf['source']['sha256'][:16]}...`. Build code at git `{(mf['code']['git_head'] or '?')[:10]}`{dirty}.",
        "",
        "## Hard checks",
        "",
        table(["Check", "Value", "Expected", "OK"],
              [[h["check"], h["value"], h["expected"], "yes" if h["ok"] else "NO"] for h in r["hard"]]),
        "",
        "## Soft checks",
        "",
        table(["Check", "Count"], [[k, v] for k, v in r["soft"].items()]),
        "",
        "## Reproductions of the feasibility study",
        "",
        *(["Not applicable to a limited build.", ""] if r["reproductions"] is None else reproductions(r["reproductions"])),
        "## Profile",
        "",
        "Games per week (weeks start on Monday, UTC):",
        "",
        table(["Week", "Diamond+-crawled", "Emerald-crawled"], prof["games_per_week"]),
        "",
        "Games per routing region:",
        "",
        table(["Region", "Diamond+-crawled", "Emerald-crawled"], prof["games_per_region"]),
        "",
        "Rank mix, a diagnostic only (Diamond+ players in the lobby, counted at collection time):",
        "",
        table(["Diamond+ players", "Diamond+-crawled", "Emerald-crawled"], prof["rank_mix_diagnostic"]),
        "",
        "Players:",
        "",
        table(["Quantity", "Value"], [[k, v] for k, v in prof["players"].items()]),
        "",
        "Skipped match ids by reason:",
        "",
        table(["Reason", "Count"], [[k, v] for k, v in prof["skipped_reasons"].items()]),
        "",
        "Blue-side win rate by platform, in games of at least 15 minutes:",
        "",
        table(["Platform", "Games", "Blue win rate", "95% interval"],
              [[name, g, f"{rate:.2%}", f"± {ci:.2%}"] for name, g, rate, ci in prof["blue_win_by_platform"]]),
        "",
        "## Coverage of crawled players' histories",
        "",
        "Descriptive only (D-019). A crawled player's history is complete at most up to the start of their last crawl.",
        "",
        table(["Quantity", "Value"], [[k, v] for k, v in cov.items() if k != "window_end_per_week"]),
        "",
        "Crawled players by the week their last crawl started:",
        "",
        table(["Week", "Players"], cov["window_end_per_week"]),
        "",
        f"Audit took {r['run']['seconds']} s. Peak memory: {r['run']['memory']}.",
        "",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/p0"))
    args = ap.parse_args()
    r = audit(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item()), encoding="utf-8")
    (args.out / "audit.md").write_text(render(r), encoding="utf-8")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'audit.md'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
