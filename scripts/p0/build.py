"""Build data/arrays/ from drafts.sqlite in one read-only pass (stage P0).

    python -m scripts.p0.build                        # full build into data/arrays
    python -m scripts.p0.build --limit 200000 --out <dir>
    python -m scripts.p0.build --force                # replace an existing build
    python -m scripts.p0.build --verify               # recompute every hash in the manifest

The build writes into <out>.partial and renames it when done, so <out> is either a complete
build with its manifest or absent. src/dataset.py documents every field.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.dataset import FIELDS, NO_BAN, ROOT, manifest, puuid_digest

DB = Path("data/collector/drafts.sqlite")
SLOTS = [f"{side}_{role}" for side in ("blue", "red") for role in ("top", "jg", "mid", "adc", "sup")]
CHUNK = 50_000
UNION_EVERY = 20
DIGEST = np.dtype([("hash", "<u8"), ("check", "<u4")])
CODE_FILES = ("scripts/p0/build.py", "src/dataset.py")
REPO = Path(__file__).resolve().parents[2]

COLUMNS = (
    "rowid, platform, region, game_creation, game_version, patch, game_duration, blue_win, "
    "blue_bans, red_bans, puuids, n_diamond_plus, n_emerald, crawled_from, collected_at, "
    + ", ".join(f"{s}_id" for s in SLOTS) + ", " + ", ".join(SLOTS)
)
(ROWID, PLATFORM, REGION, CREATION, VERSION, PATCH, DURATION, BLUE_WIN, BLUE_BANS, RED_BANS,
 PUUIDS, N_DIAMOND, N_EMERALD, CRAWLED_FROM, COLLECTED_AT) = range(15)
CHAMP_IDS = slice(15, 25)
CHAMP_NAMES = slice(25, 35)


def version_key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


class Codes:
    """Gives each new value the next integer. sort_codes() renumbers them into sorted order."""

    def __init__(self, key=None):
        self.index: dict = {}
        self.key = key

    def __call__(self, value) -> int:
        return self.index.setdefault(value, len(self.index))

    def sort_codes(self) -> tuple[list, np.ndarray]:
        values = sorted(self.index, key=self.key)
        old_to_new = np.empty(len(values), dtype=np.int64)
        for new, value in enumerate(values):
            old_to_new[self.index[value]] = new
        return values, old_to_new


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def peak_memory_mb() -> dict:
    """Peak working set (includes memory-mapped file pages) and peak private memory, Windows only."""
    if os.name != "nt":
        return {}
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get_info(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return {"peak_working_set_mb": round(c.PeakWorkingSetSize / 2**20), "peak_private_mb": round(c.PeakPagefileUsage / 2**20)}


def code_version() -> dict:
    def git(*args: str) -> str | None:
        # None when git is missing or this is not a repository; the file hashes still identify the code.
        try:
            r = subprocess.run(["git", *args], capture_output=True, text=True)
        except OSError:
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    return {"git_head": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "files": {f: sha256(REPO / f) for f in CODE_FILES}}


def connect(db: Path) -> sqlite3.Connection:
    wal = db.with_name(db.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise SystemExit(f"{wal} is not empty, so the database file alone is not the whole dataset")
    # immutable=1: SQLite trusts that the file cannot change and skips locking. Safe only with an empty WAL.
    return sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True)


CODE_FIELDS = {"champion": ["champ", "bans"], "platform": ["platform", "roster_platform", "progress_platform"],
               "tier": ["roster_tier"], "division": ["roster_division"]}
BLOCK = 1_000_000


def renumber(arr: np.ndarray, old_to_new: np.ndarray, skip: int | None = None) -> None:
    """Replace each code by old_to_new[code], block by block, leaving `skip` values alone."""
    for start in range(0, len(arr), BLOCK):
        block = np.array(arr[start:start + BLOCK])
        used = block != skip if skip is not None else slice(None)
        block[used] = old_to_new[block[used]]
        arr[start:start + BLOCK] = block


def assign_players(digests: np.ndarray, player: np.ndarray, uniq: np.ndarray) -> int:
    """Write dense player ids (positions in the sorted unique hashes) and count 64-bit collisions.

    Two different PUUIDs with the same 64-bit hash would share an id but almost surely differ in
    their 32-bit check value, so an id with more than one check value is a collision.
    """
    lo = np.full(len(uniq), np.iinfo(np.uint32).max, dtype=np.uint32)
    hi = np.zeros(len(uniq), dtype=np.uint32)
    for start in range(0, len(player), BLOCK):
        d = np.array(digests[start:start + BLOCK])
        ids = np.searchsorted(uniq, d["hash"]).astype(np.uint32)
        player[start:start + BLOCK] = ids
        np.minimum.at(lo, ids.ravel(), d["check"].ravel())
        np.maximum.at(hi, ids.ravel(), d["check"].ravel())
    return int((lo != hi).sum())


def build(db: Path, out: Path, limit: int | None = None) -> dict:
    """Build the arrays for `db` into `out`. Returns the manifest."""
    conn = connect(db)
    try:
        return build_from(conn, db, out, limit)
    finally:
        conn.close()


def build_from(conn: sqlite3.Connection, db: Path, out: Path, limit: int | None) -> dict:
    t0 = time.time()
    code = code_version()  # before any work, so later edits to the code cannot change what is recorded
    n_rows = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    n = min(n_rows, limit) if limit else n_rows

    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    def new(name: str, shape: tuple, dtype=None) -> np.ndarray:
        return np.lib.format.open_memmap(tmp / f"{name}.npy", mode="w+", dtype=dtype or FIELDS[name].dtype, shape=shape)

    a = {name: new(name, (n, 10)) for name in ("champ", "bans")}
    for name in ("patch", "version", "platform", "region", "game_creation", "blue_win", "duration",
                 "n_diamond_plus", "n_emerald", "crawled_from", "collected_at", "rowid"):
        a[name] = new(name, (n,))
    digests = np.lib.format.open_memmap(tmp / "_digests.npy", mode="w+", dtype=DIGEST, shape=(n, 10))

    codes = {
        "champion": Codes(), "patch": Codes(version_key), "version": Codes(version_key),
        "platform": Codes(), "region": Codes(), "crawled_from": Codes(), "tier": Codes(), "division": Codes(),
    }
    champ_lut = np.full(4096, NO_BAN, dtype=np.uint8)

    def champ_code(riot_ids: np.ndarray) -> np.ndarray:
        for cid in np.unique(riot_ids[champ_lut[riot_ids] == NO_BAN]):
            champ_lut[cid] = codes["champion"](int(cid))
        assert len(codes["champion"].index) < NO_BAN
        return champ_lut[riot_ids]

    checks = dict.fromkeys(("dup_player_in_game", "dup_champion_in_game", "banned_and_picked", "ban_list_not_5",
                            "puuid_not_78_chars", "patch_not_version_prefix"), 0)
    id_name_pairs: set[tuple[int, str]] = set()
    uniq = np.empty(0, dtype=np.uint64)
    pending: list[np.ndarray] = []

    cur = conn.execute(f"SELECT {COLUMNS} FROM matches ORDER BY rowid LIMIT ?", (n,))
    i = 0
    while rows := cur.fetchmany(CHUNK):
        k = len(rows)
        s = slice(i, i + k)
        cols = list(zip(*rows))

        ids = np.array(cols[CHAMP_IDS], dtype=np.int64).T
        a["champ"][s] = champ_code(ids)
        for j in range(10):
            id_name_pairs.update(zip(cols[CHAMP_IDS.start + j], cols[CHAMP_NAMES.start + j]))
        ordered = np.sort(ids, axis=1)
        checks["dup_champion_in_game"] += int((ordered[:, 1:] == ordered[:, :-1]).any(axis=1).sum())

        raw_bans = np.full((k, 10), -1, dtype=np.int64)
        chunk_digests = []
        for r, row in enumerate(rows):
            blue, red = json.loads(row[BLUE_BANS]), json.loads(row[RED_BANS])
            checks["ban_list_not_5"] += len(blue) != 5 or len(red) != 5
            raw_bans[r, :len(blue[:5])] = blue[:5]
            raw_bans[r, 5:5 + len(red[:5])] = red[:5]
            puuids = json.loads(row[PUUIDS])
            if len(puuids) != 10:
                raise SystemExit(f"rowid {row[ROWID]} has {len(puuids)} players")
            checks["dup_player_in_game"] += len(set(puuids)) != 10
            checks["puuid_not_78_chars"] += sum(len(p) != 78 for p in puuids)
            chunk_digests.append(b"".join(map(puuid_digest, puuids)))
        banned = raw_bans > 0
        bans = np.full((k, 10), NO_BAN, dtype=np.uint8)
        bans[banned] = champ_code(raw_bans[banned])
        a["bans"][s] = bans
        hit = (raw_bans[:, :, None] == ids[:, None, :]) & banned[:, :, None]
        checks["banned_and_picked"] += int(hit.any(axis=(1, 2)).sum())

        d = np.frombuffer(b"".join(chunk_digests), dtype=DIGEST).reshape(k, 10)
        digests[s] = d
        pending.append(np.unique(d["hash"]))
        if len(pending) == UNION_EVERY:
            uniq = np.unique(np.concatenate([uniq, *pending]))
            pending = []

        checks["patch_not_version_prefix"] += sum(p != ".".join(v.split(".")[:2]) for p, v in zip(cols[PATCH], cols[VERSION]))
        for name, col in (("patch", PATCH), ("version", VERSION), ("platform", PLATFORM), ("region", REGION),
                          ("crawled_from", CRAWLED_FROM)):
            a[name][s] = np.fromiter(map(codes[name], cols[col]), dtype=np.int64, count=k)
        a["rowid"][s] = cols[ROWID]
        a["game_creation"][s] = cols[CREATION]
        a["collected_at"][s] = cols[COLLECTED_AT]
        a["duration"][s] = cols[DURATION]
        a["blue_win"][s] = cols[BLUE_WIN]
        a["n_diamond_plus"][s] = cols[N_DIAMOND]
        a["n_emerald"][s] = [-1 if x is None else x for x in cols[N_EMERALD]]

        i += k
        if i % 1_000_000 == 0:
            print(f"{i:,} of {n:,} games, {time.time() - t0:.0f}s", flush=True)
    assert i == n, (i, n)
    uniq = np.unique(np.concatenate([uniq, *pending]))
    del pending

    # Collector bookkeeping (audit only). Hashes map to dense ids once `uniq` is final.
    def player_of(hashes: np.ndarray) -> np.ndarray:
        pos = np.minimum(np.searchsorted(uniq, hashes), len(uniq) - 1)
        return np.where(uniq[pos] == hashes, pos, -1)

    def hashes_of(puuids) -> np.ndarray:
        return np.frombuffer(b"".join(puuid_digest(p) for p in puuids), dtype=DIGEST)["hash"].copy()

    def code_array(name: str, values) -> np.ndarray:
        return np.array([codes[name]("" if v is None else v) for v in values], dtype=np.int64)

    def or_minus_one(values) -> np.ndarray:
        return np.array([-1 if v is None else v for v in values], dtype=np.int64)

    def read_table(sql: str, convert) -> dict[str, np.ndarray]:
        """Run `sql` 50,000 rows at a time, so memory depends on the chunk, not the table."""
        parts = []
        cur = conn.execute(sql)
        while rows := cur.fetchmany(CHUNK):
            parts.append(convert(*zip(*rows)))
        return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}

    small = read_table(
        "SELECT platform, puuid, tier, division, lp, games, seen_at FROM roster ORDER BY rowid",
        lambda platform, puuid, tier, division, lp, games, seen_at: {
            "roster_hash": hashes_of(puuid), "roster_platform": code_array("platform", platform),
            "roster_tier": code_array("tier", tier), "roster_division": code_array("division", division),
            "roster_lp": or_minus_one(lp), "roster_games": or_minus_one(games), "roster_seen_at": np.array(seen_at)})
    small |= read_table(
        "SELECT platform, puuid, crawled_until, last_attempt, found FROM progress ORDER BY rowid",
        lambda platform, puuid, crawled_until, last_attempt, found: {
            "progress_hash": hashes_of(puuid), "progress_platform": code_array("platform", platform),
            "progress_crawled_until": or_minus_one(crawled_until), "progress_last_attempt": np.array(last_attempt),
            "progress_found": or_minus_one(found)})
    small["roster_player"] = player_of(small["roster_hash"])
    small["progress_player"] = player_of(small["progress_hash"])

    # Renumber every code into sorted order.
    tables = {}
    for name, c in codes.items():
        values, old_to_new = c.sort_codes()
        tables[name] = values
        for field in CODE_FIELDS.get(name, [name]):
            renumber(a[field] if field in a else small[field], old_to_new, skip=NO_BAN if field == "bans" else None)
    names = dict(id_name_pairs)
    tables["champion"] = [[cid, names.get(cid)] for cid in tables["champion"]]
    ids_per_name: dict[str, int] = {}
    for cid, name in id_name_pairs:
        ids_per_name[name] = ids_per_name.get(name, 0) + 1
    checks["champion_name_conflicts"] = (len(id_name_pairs) - len(names)) + sum(v - 1 for v in ids_per_name.values())

    player = new("player", (n, 10))
    checks["hash64_collisions"] = assign_players(digests, player, uniq)
    del digests
    (tmp / "_digests.npy").unlink()
    np.save(tmp / "player_hash.npy", uniq)
    for name, arr in small.items():
        np.save(tmp / f"{name}.npy", arr.astype(FIELDS[name].dtype))
    for arr in (*a.values(), player):
        arr.flush()
    del a, player

    arrays = {}
    for f in sorted(tmp.glob("*.npy")):
        arr = np.load(f, mmap_mode="r")
        arrays[f.stem] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": sha256(f)}
        del arr
    missing = set(FIELDS) ^ set(arrays)
    assert not missing, f"fields and files differ: {missing}"

    stat = db.stat()
    tables_info = {}
    for t in ("matches", "skipped", "roster", "progress", "meta"):
        rows, max_rowid = conn.execute(f"SELECT COUNT(*), MAX(rowid) FROM {t}").fetchone()
        tables_info[t] = {"rows": rows, "max_rowid": max_rowid}
    m = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "limit": limit,
        "n_games": n,
        "n_players": len(uniq),
        "source": {
            "path": db.as_posix(), "bytes": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "sha256": sha256(db), "wal_bytes": 0,
        },
        "tables": tables_info,
        "schema": [r[0] for r in conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name")],
        "collector_meta": dict(conn.execute("SELECT key, value FROM meta ORDER BY key")),
        "skipped_reasons": dict(conn.execute("SELECT reason, COUNT(*) FROM skipped GROUP BY reason ORDER BY 2 DESC")),
        "codes": tables,
        "checks": checks,
        "arrays": arrays,
        "code": code,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "sqlite": sqlite3.sqlite_version},
    }
    m["run"] = {"seconds": round(time.time() - t0), "memory": peak_memory_mb()}
    (tmp / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return m


def verify(root: Path) -> int:
    m = manifest(root)
    problems = []
    src = Path(m["source"]["path"])
    wal = src.with_name(src.name + "-wal")
    if src.stat().st_size != m["source"]["bytes"]:
        problems.append(f"{src}: size changed")
    if wal.exists() and wal.stat().st_size:
        problems.append(f"{wal}: not empty")
    print(f"hashing {src} ...", flush=True)
    if sha256(src) != m["source"]["sha256"]:
        problems.append(f"{src}: SHA-256 changed")
    files = {f.stem for f in root.glob("*.npy")}
    for name in sorted(files | set(m["arrays"])):
        if name not in m["arrays"] or name not in files:
            problems.append(f"{name}.npy: in only one of manifest and folder")
        elif sha256(root / f"{name}.npy") != m["arrays"][name]["sha256"]:
            problems.append(f"{name}.npy: SHA-256 changed")
    for p in problems:
        print("DIFFERENT:", p)
    print("no differences" if not problems else f"{len(problems)} differences")
    return 1 if problems else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--limit", type=int, help="build from the first N games only, for development")
    ap.add_argument("--force", action="store_true", help="replace an existing build")
    ap.add_argument("--verify", action="store_true", help="recompute the source and array hashes in the manifest")
    args = ap.parse_args()
    if args.verify:
        sys.exit(verify(args.out))
    if (args.out / "manifest.json").exists() and not args.force:
        sys.exit(f"{args.out} already holds a build; pass --force to replace it")
    m = build(args.db, args.out, args.limit)
    print(json.dumps({k: m[k] for k in ("n_games", "n_players", "checks", "run")}, indent=1))


if __name__ == "__main__":
    main()
