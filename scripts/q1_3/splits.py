"""Write Q1's split manifest (stage 1.3).

    python -m scripts.q1_3.splits                                   # data/arrays -> outputs/q1_3/
    python -m scripts.q1_3.splits --root <arrays> --out <dir> --selection <selection.json>

No split is stored: src/splits.py applied to the P0 arrays is the split (docs/research/Q1.3.md §14).
splits.json and splits.md pin it with the keys and fractions, SHA-256 hashes of the fold,
reservation and subsample assignments, counts per fold, patch and server, and the size of every fit
in splits.designs(). They also recompute the sizes behind the leave-players-out design (Q1.3 §2.2,
§3.2, §3.3, §4.2): the readout at the chosen reserve share, a sweep over other shares, and the same
readout inside the Diamond+-crawled games. Exits with status 1 if a hard check fails. Reads only the
arrays, their manifest and the Q1.2 selection manifest, never drafts.sqlite.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.p0.audit import table
from scripts.p0.build import REPO, code_version, peak_memory_mb, sha256
from src import dataset, selection, splits
from src.selection import TEAM
from src.splits import (FOLD_BOUNDS, FOLD_KEY, FOLDS, HELD_OUT_SERVERS, RESERVE_KEY, RESERVE_SHARE, SINGLE_SOURCE,
                        SUBSAMPLE_KEYS, TEST, TRAIN)

READ = ("duration", "rowid", "player", "player_hash", "platform", "crawled_from", "patch", "blue_win", "champ",
        "progress_player")
FILES = ("src/splits.py", "src/selection.py", "src/dataset.py", "scripts/q1_3/splits.py")
SLOTS = 2 * TEAM
SWEEP = (0.01, 0.02, 0.05, 0.10, 0.20)
QUANTILES = (0.5, 0.9, 0.99)
MEMORY_LIMIT_MB = 1_500
CLASSES = ("lane", "cross_role", "ally")
PAIRS = [(a, b, "ally" if a // TEAM == b // TEAM else "lane" if a % TEAM == b % TEAM else "cross_role")
         for a, b in itertools.combinations(range(SLOTS), 2)]
TERMS_PER_GAME = Counter(c for *_, c in PAIRS)
BRIEF = {  # docs/research/Q1.3.md §3.2, §3.3, §4.1 and §4.2
    "fold_sizes": [8_013_207, 1_146_704, 2_290_465],
    "test_k": [1_873_989, 380_067, 34_512, 1_828, 69] + [0] * 6,
    "leave_players_out_train": 6_552_468,
    "both_reserved": {"lane": 4_523, "cross_role": 18_175, "ally": 17_712},
}
HASHES = {
    "fold_sha256": "splits.folds(rowid).tobytes() over the selected games, in selection order",
    "reserved_ids_sha256": "splits.reserved_ids(player_hash).astype(uint8).tobytes(), one byte per dense player id",
    "reserved_count_sha256": "splits.load().reserved.tobytes(), k per selected game",
    "subsample_sha256": "per key, np.argsort(splits.unit(rowid[train], key), kind='stable').astype(int64).tobytes()",
}


def check(name: str, value, expected, ok: bool | None = None) -> dict:
    return {"check": name, "value": value, "expected": expected, "ok": value == expected if ok is None else ok}


def sources(root: Path, read: tuple[str, ...], sel: dict, keep: np.ndarray) -> tuple[dict, list[dict]]:
    """The P0 and selection manifests a report derives from, and hard checks that both still hold."""
    m = dataset.manifest(root)
    mask_sha256 = hashlib.sha256(keep.astype(np.uint8).tobytes()).hexdigest()
    out = {"p0": {"built_at": m["built_at"], "limit": m["limit"], "n_games": m["n_games"], "source_sha256": m["source"]["sha256"],
                  "code_git_head": m["code"]["git_head"], "arrays": {name: m["arrays"][name]["sha256"] for name in read}},
           "selection": {"mask_sha256": mask_sha256, "manifest_mask_sha256": sel["mask_sha256"], "selected": int(keep.sum())}}
    hard = [check("arrays whose SHA-256 differs from the P0 manifest",
                  [name for name in read if sha256(Path(root) / f"{name}.npy") != m["arrays"][name]["sha256"]], []),
            check("selection mask SHA-256 equals the Q1.2 selection manifest", mask_sha256, sel["mask_sha256"])]
    return out, hard


def finish(r: dict, t0: float, files: tuple[str, ...]) -> None:
    """Record the run and fail a hard check above the memory limit. Off Windows peak memory is not measured."""
    r["run"] = {"seconds": round(time.time() - t0, 1), "memory": peak_memory_mb(),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__},
                "code": {**code_version(), "files": {f: sha256(REPO / f) for f in files}}}
    peak = r["run"]["memory"].get("peak_private_mb")
    r["hard"].append(check(f"peak private memory under {MEMORY_LIMIT_MB:,} MB", peak, f"under {MEMORY_LIMIT_MB:,}",
                           ok=peak is None or peak < MEMORY_LIMIT_MB))


def ratio(a, b) -> float | None:
    return float(a / b) if b else None


def mean(x: np.ndarray) -> float | None:
    return float(np.mean(x)) if len(x) else None


def quantiles(x: np.ndarray, qs=QUANTILES) -> dict | None:
    if not len(x):
        return None
    return {**{f"p{100 * q:g}": float(v) for q, v in zip(qs, np.quantile(x, qs))}, "max": x.max().item()}


def crosstab(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> np.ndarray:
    return np.bincount(a.astype(np.int64) * nb + b, minlength=na * nb).reshape(na, nb)


def tv(a: np.ndarray, b: np.ndarray, n: int) -> float | None:
    """Total variation distance between the distributions of codes a and b over n codes."""
    if not len(a) or not len(b):
        return None
    return float(0.5 * np.abs(np.bincount(a, minlength=n) / len(a) - np.bincount(b, minlength=n) / len(b)).sum())


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()


def manifest(root: Path, sel: dict) -> dict:
    t0 = time.time()
    codes = dataset.codes(root)
    n_patch, n_platform = len(codes["patch"]), len(codes["platform"])
    keep = selection.mask(root)
    r, hard = sources(root, READ, sel, keep)

    champ = np.asarray(dataset.load("champ", root))[keep]
    conventional = ~selection.rare_role(champ, selection.role_counts(champ)).any(axis=1)
    del champ
    patch = np.asarray(dataset.load("patch", root))[keep]
    blue_win = np.asarray(dataset.load("blue_win", root))[keep]

    split = splits.load(root)
    train, test = split.fold == TRAIN, split.fold == TEST
    fold_sizes = np.bincount(split.fold, minlength=len(FOLDS))
    phash = np.asarray(dataset.load("player_hash", root))

    r["definition"] = {
        "unit": "u(x, key) = (splitmix64(x XOR splitmix64(key)) >> 11) * 2^-53",
        "fold_key": hex(FOLD_KEY), "fold_bounds": list(FOLD_BOUNDS), "folds": list(FOLDS),
        "reserve_key": hex(RESERVE_KEY), "reserve_share": RESERVE_SHARE,
        "subsample_keys": [hex(k) for k in SUBSAMPLE_KEYS], "held_out_servers": list(HELD_OUT_SERVERS),
        "single_source": SINGLE_SOURCE,
        "id_namespaces": "Player ids are per crawl: the Diamond+ and Emerald crawls share no player id (Q1.3 §3.5), "
                         "so a reserved id's person may train under the other crawl's id.",
    }
    r["hashes"] = {
        "fold_sha256": digest(split.fold),
        "reserved_ids_sha256": digest(splits.reserved_ids(phash).astype(np.uint8)),
        "reserved_count_sha256": digest(split.reserved),
        "subsample_sha256": {hex(key): digest(np.argsort(splits.unit(split.rowid[train], key), kind="stable").astype(np.int64))
                             for key in SUBSAMPLE_KEYS},
    }
    r["hash_definitions"] = HASHES

    by_patch = crosstab(split.fold, patch, len(FOLDS), n_patch)
    shares = by_patch / np.maximum(fold_sizes, 1)[:, None]
    filled = fold_sizes > 0
    r["folds"] = {
        "sizes": dict(zip(FOLDS, fold_sizes.tolist())),
        "per_patch": [{"patch": p, **dict(zip(FOLDS, by_patch[:, i].tolist())),
                       **{f"share_{f}": float(shares[j, i]) for j, f in enumerate(FOLDS)}}
                      for i, p in enumerate(codes["patch"])],
        "max_patch_share_difference": float(np.ptp(shares[filled], axis=0).max()) if filled.any() else None,
        "per_platform": [{"platform": s, **dict(zip(FOLDS, counts.tolist()))}
                         for s, counts in zip(codes["platform"], crosstab(split.fold, split.platform, len(FOLDS), n_platform).T)
                         if counts.any()],
    }

    sizes = {name: [int(m.sum()) for m in d] for name, d in splits.designs(split, codes).items()}
    r["designs"] = [{"design": name, **dict(zip(FOLDS, s)), "train_share_of_train_fold": ratio(s[0], fold_sizes[TRAIN])}
                    for name, s in sizes.items()]

    player = dataset.load("player", root)
    pte = np.asarray(player[np.flatnonzero(keep)[test]])
    progress = np.asarray(dataset.load("progress_player", root, audit=True))
    crawled = np.zeros(len(phash), dtype=bool)
    crawled[progress[progress >= 0]] = True

    def reservation(reserved: np.ndarray, k: np.ndarray, within: np.ndarray) -> dict:
        """Sizes of one reservation over the selected games in `within`: what M- trains on, and what the
        game-level and term-level readouts score on the test fold (Q1.3 §4.2)."""
        tr, te = train & within, test & within
        pool = tr & (k == 0)
        ids = pte[within[test]]
        rp = reserved[ids]
        deg = np.bincount(ids.ravel(), minlength=len(reserved))
        held = reserved & (deg > 0)
        k_test = k[te]
        hit = k_test > 0
        both, one = dict.fromkeys(CLASSES, 0), dict.fromkeys(CLASSES, 0)
        for a, b, c in PAIRS:
            both[c] += int((rp[:, a] & rp[:, b]).sum())
            one[c] += int((rp[:, a] ^ rp[:, b]).sum())
        n_in, n_clean = int(within.sum()), int((within & (k == 0)).sum())
        return {
            "games": n_in, "clean": n_clean, "clean_share": ratio(n_clean, n_in),
            "train": int(tr.sum()), "train_clean": int(pool.sum()), "train_clean_share": ratio(pool.sum(), tr.sum()),
            "test": len(k_test), "test_with_reserved": int(hit.sum()), "mean_k_with_reserved": mean(k_test[hit]),
            "test_k": np.bincount(k_test, minlength=SLOTS + 1).tolist(), "mean_k": mean(k_test),
            "var_k": float(k_test.var()) if len(k_test) else None,
            "reserved_ids_in_test": int(held.sum()), "reserved_crawled_ids_in_test": int((held & crawled).sum()),
            "test_games_per_reserved_id": quantiles(deg[held]),
            "both_reserved": both, "one_reserved": one, "terms": {c: TERMS_PER_GAME[c] * len(k_test) for c in CLASSES},
            "composition": {
                "blue_win_rate": {"train": mean(blue_win[tr]), "clean": mean(blue_win[pool])},
                "conventional_share": {"train": mean(conventional[tr]), "clean": mean(conventional[pool])},
                "patch_tv": tv(patch[tr], patch[pool], n_patch),
                "platform_tv": tv(split.platform[tr], split.platform[pool], n_platform),
            },
        }

    everything = np.ones(len(split.fold), dtype=bool)
    reserved = splits.reserved_ids(phash)
    r["leave_players_out"] = {"share": RESERVE_SHARE, **reservation(reserved, split.reserved, everything)}
    source = split.source == codes["crawled_from"].index(SINGLE_SOURCE)
    r["single_source"] = {"source": SINGLE_SOURCE, "folds": dict(zip(FOLDS, np.bincount(split.fold[source], minlength=len(FOLDS)).tolist())),
                          "share": RESERVE_SHARE, **reservation(reserved, split.reserved, source)}
    differs = int((splits.reserved_count(player, reserved)[keep] != split.reserved).sum())
    r["sweep"] = []
    for f in SWEEP:
        res = splits.reserved_ids(phash, f)
        r["sweep"].append({"share": f, "expected_clean_share": (1 - f) ** SLOTS,
                           **reservation(res, splits.reserved_count(player, res)[keep], everything)})

    lpo = r["leave_players_out"]
    hard += [
        check("fold sizes sum to the selected games", int(fold_sizes.sum()), int(keep.sum())),
        check("games whose k from splits.reserved_count differs from splits.load()", differs, 0),
        check("brief §4.1: fold sizes", fold_sizes.tolist(), BRIEF["fold_sizes"]),
        check("brief §4.2: test-fold k distribution at f = 2%", lpo["test_k"], BRIEF["test_k"]),
        check("brief §3.2: leave-players-out training games at f = 2%", sizes["leave_players_out"][TRAIN],
              BRIEF["leave_players_out_train"]),
        check("brief §3.3: test-fold terms with both ids reserved at f = 2%", lpo["both_reserved"], BRIEF["both_reserved"]),
    ]
    r["hard"] = hard
    finish(r, t0, FILES)
    return r


def pct(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}%}"


def num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def provenance_lines(r: dict, title: str, command: str) -> list[str]:
    p0, s, run = r["p0"], r["selection"], r["run"]
    limited = "" if p0["limit"] is None else f", limited to the first {p0['limit']:,}"
    dirty = " with uncommitted changes" if run["code"]["git_dirty"] else ""
    return [
        f"# {title}",
        "",
        f"Generated by `{command}` from the P0 build of {p0['built_at']} ({p0['n_games']:,} games{limited}). "
        f"Source SHA-256 `{p0['source_sha256'][:16]}...`. This code at git `{(run['code']['git_head'] or '?')[:10]}`{dirty}. "
        f"Selection: {s['selected']:,} games, mask SHA-256 `{s['mask_sha256']}`.",
        "",
        "## Hard checks",
        "",
        table(["Check", "Value", "Expected", "OK"], [[h["check"], h["value"], h["expected"], "yes" if h["ok"] else "NO"] for h in r["hard"]]),
        "",
    ]


def run_lines(r: dict) -> list[str]:
    run = r["run"]
    memory = run["memory"]
    peak = (f"Peak private memory {memory['peak_private_mb']:,} MB, peak working set {memory['peak_working_set_mb']:,} MB."
            if memory else "Peak memory not measured on this platform.")
    return ["## Run", "", f"{run['seconds']} s. {peak} Python {run['environment']['python']}, numpy {run['environment']['numpy']}.",
            "", table(["File", "SHA-256"], [[f, f"`{h}`"] for f, h in run["code"]["files"].items()]), ""]


def readout_lines(x: dict) -> list[str]:
    q = x["test_games_per_reserved_id"] or {}
    return [
        f"{x['test']:,} test games, of which {x['test_with_reserved']:,} hold at least one reserved id "
        f"(mean {num(x['mean_k_with_reserved'])} among them). Mean k {num(x['mean_k'], 4)}, variance {num(x['var_k'], 4)}. "
        f"M- trains on {x['train_clean']:,} of the {x['train']:,} train-fold games ({pct(x['train_clean_share'], 1)}).",
        "",
        table(["k", "Test games"], [[k, n] for k, n in enumerate(x["test_k"]) if n or k <= 4]),
        "",
        f"Reserved ids with a test game: {x['reserved_ids_in_test']:,}, of which {x['reserved_crawled_ids_in_test']:,} are crawled "
        f"(in `progress`). Test games per such id: median {q.get('p50', 'n/a')}, 90th percentile {q.get('p90', 'n/a')}, "
        f"99th percentile {q.get('p99', 'n/a')}, max {q.get('max', 'n/a')}.",
        "",
        table(["Term class", "Both ids reserved", "One id reserved", "All test-fold terms"],
              [[c, x["both_reserved"][c], x["one_reserved"][c], x["terms"][c]] for c in CLASSES]),
        "",
    ]


def render(r: dict) -> str:
    d, h, fo = r["definition"], r["hashes"], r["folds"]
    lines = provenance_lines(r, "Q1.3 split manifest", "python -m scripts.q1_3.splits") + [
        "## Definition",
        "",
        f"`{d['unit']}`. Folds: {', '.join(d['folds'])} by `u(rowid, {d['fold_key']})` against bounds {d['fold_bounds']}. "
        f"Reserved ids: `u(player_hash, {d['reserve_key']}) < {d['reserve_share']}`. "
        f"Subsample keys: {', '.join(d['subsample_keys'])}. Held-out servers: {', '.join(d['held_out_servers'])}. "
        f"Single source: {d['single_source']}.",
        "",
        d["id_namespaces"],
        "",
        "## Hashes",
        "",
        table(["Assignment", "SHA-256", "Of"],
              [[name, f"`{h[name]}`", r["hash_definitions"][name]] for name in ("fold_sha256", "reserved_ids_sha256", "reserved_count_sha256")]
              + [[f"subsample_sha256 {key}", f"`{v}`", r["hash_definitions"]["subsample_sha256"]] for key, v in h["subsample_sha256"].items()]),
        "",
        "## Folds",
        "",
        table(["Fold", "Games"], [[f, n] for f, n in fo["sizes"].items()]),
        "",
        table(["Patch"] + list(FOLDS) + [f"Share of {f}" for f in FOLDS],
              [[x["patch"]] + [x[f] for f in FOLDS] + [pct(x[f"share_{f}"]) for f in FOLDS] for x in fo["per_patch"]]),
        "",
        f"Largest difference in a patch's share between folds: {num(100 * fo['max_patch_share_difference'], 3) if fo['max_patch_share_difference'] is not None else 'n/a'} percentage points.",
        "",
        table(["Server"] + list(FOLDS), [[x["platform"]] + [x[f] for f in FOLDS] for x in fo["per_platform"]]),
        "",
        "## Designs",
        "",
        "Every fit `splits.designs()` defines: the games it trains on, tunes on and is scored on.",
        "",
        table(["Design"] + list(FOLDS) + ["Train share of the train fold"],
              [[x["design"]] + [x[f] for f in FOLDS] + [pct(x["train_share_of_train_fold"], 1)] for x in r["designs"]]),
        "",
        f"## Leave-players-out readout at f = {pct(r['leave_players_out']['share'], 0)}",
        "",
        *readout_lines(r["leave_players_out"]),
        "## Reservation sweep",
        "",
        "Each share reserves the ids with `u(player_hash, key) < f`, so a smaller share's ids are inside every larger share's.",
        "",
        table(["f", "Clean share of the selection", "(1 - f)^10", "Difference (points)"],
              [[pct(x["share"], 0), pct(x["clean_share"], 3), pct(x["expected_clean_share"], 3),
                num(None if x["clean_share"] is None else 100 * (x["clean_share"] - x["expected_clean_share"]), 3)] for x in r["sweep"]]),
        "",
        table(["f", "Training games (train fold, no reserved id)", "Share of the train fold", "Test games with a reserved id",
               "Mean reserved ids in those games", "Reserved ids in the test fold (crawled)", "Variance of k in the test fold"],
              [[pct(x["share"], 0), x["train_clean"], pct(x["train_clean_share"], 1), x["test_with_reserved"],
                num(x["mean_k_with_reserved"]), f"{x['reserved_ids_in_test']:,} ({x['reserved_crawled_ids_in_test']:,})",
                num(x["var_k"], 3)] for x in r["sweep"]]),
        "",
        table(["f"] + [f"Test-fold {c} terms with both ids reserved" for c in CLASSES],
              [[pct(x["share"], 0)] + [x["both_reserved"][c] for c in CLASSES] for x in r["sweep"]]),
        "",
        "Composition of the clean training pool against the whole train fold:",
        "",
        table(["f", "Blue win rate, train fold", "Clean pool", "Patch TV distance", "Server TV distance",
               "Conventional drafts, train fold", "Clean pool"],
              [[pct(x["share"], 0), pct(c["blue_win_rate"]["train"], 3), pct(c["blue_win_rate"]["clean"], 3), pct(c["patch_tv"], 3),
                pct(c["platform_tv"], 3), pct(c["conventional_share"]["train"], 3), pct(c["conventional_share"]["clean"], 3)]
               for x in r["sweep"] for c in [x["composition"]]]),
        "",
        f"## Single source: {r['single_source']['source']}-crawled games",
        "",
        f"{r['single_source']['games']:,} selected games: "
        + ", ".join(f"{n:,} {f}" for f, n in r["single_source"]["folds"].items())
        + f". Leave-players-out at f = {pct(r['single_source']['share'], 0)}:",
        "",
        *readout_lines(r["single_source"]),
        *run_lines(r),
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_3"))
    ap.add_argument("--selection", type=Path, default=Path("outputs/q1_2/selection.json"))
    args = ap.parse_args()
    r = manifest(args.root, json.loads(args.selection.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "splits.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item()), encoding="utf-8")
    (args.out / "splits.md").write_text(render(r), encoding="utf-8")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'splits.md'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
