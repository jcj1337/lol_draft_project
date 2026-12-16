"""A five-game drafts.sqlite for tests. Each game stands for one class of real data.

| Game     | What it covers                                                                     |
|----------|------------------------------------------------------------------------------------|
| KR_1     | KR and ASIA, patch 16.20 inserted before 16.19, one ban used, players shared with EUW1_10 |
| EUW1_10  | a champion banned but never picked, the same champion banned by both teams        |
| EUW1_200 | Emerald-crawled with n_emerald set, no bans, 899 s (just under 15 minutes), rank counts summing to 11 |
| KR_3000  | patch 16.9 (sorts before 16.19), all ten bans used, stored before it ended         |
| NA1_5    | AMERICAS, exactly 900 s, created 1,000 s before `since`                            |

Times are chosen so the audit's coverage counts have known answers (see tests/test_audit.py).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from scripts.p0.build import SLOTS, connect
from src import dataset
from src.dataset import FIELDS, NO_BAN, puuid_hash

# The collector's schema (SCHEMA in legacy/collector/collect_drafts.py), copied because the collector is retired.
SCHEMA = f"""
CREATE TABLE matches (
    match_id TEXT PRIMARY KEY, platform TEXT NOT NULL, region TEXT NOT NULL, game_creation INTEGER NOT NULL,
    game_version TEXT NOT NULL, patch TEXT NOT NULL, game_duration INTEGER NOT NULL,
    {", ".join(f"{s} TEXT NOT NULL" for s in SLOTS)}, {", ".join(f"{s}_id INTEGER NOT NULL" for s in SLOTS)},
    blue_win INTEGER NOT NULL, blue_bans TEXT NOT NULL, red_bans TEXT NOT NULL, puuids TEXT NOT NULL,
    n_diamond_plus INTEGER NOT NULL, collected_at INTEGER NOT NULL, n_emerald INTEGER,
    crawled_from TEXT NOT NULL DEFAULT 'diamond_plus');
CREATE TABLE skipped (match_id TEXT PRIMARY KEY, reason TEXT NOT NULL);
CREATE TABLE roster (platform TEXT NOT NULL, puuid TEXT NOT NULL, tier TEXT, division TEXT, lp INTEGER,
    games INTEGER, seen_at INTEGER NOT NULL, PRIMARY KEY (platform, puuid));
CREATE TABLE progress (platform TEXT NOT NULL, puuid TEXT NOT NULL, crawled_until INTEGER,
    last_attempt INTEGER NOT NULL, found INTEGER, PRIMARY KEY (platform, puuid));
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
CHAMPS = [(266, "Aatrox"), (103, "Ahri"), (84, "Akali"), (166, "Akshan"), (12, "Alistar"), (32, "Amumu"),
          (34, "Anivia"), (1, "Annie"), (523, "Aphelios"), (22, "Ashe"), (136, "AurelionSol"), (268, "Azir"),
          (432, "Bard"), (200, "Belveth"), (53, "Blitzcrank"), (63, "Brand"), (201, "Braum"), (233, "Briar"),
          (51, "Caitlyn"), (164, "Camille")]
BAN_ONLY = 893
NONE = [-1] * 5
SINCE = 1_000_000
DAY = 86_400
REFRESH = {"EUW1": 1_200_000 + 8 * DAY, "KR": 1_400_000, "NA1": 1_400_000}


def puuid(i: int) -> str:
    return f"p{i:077d}"


def cid(k: int) -> int:
    return CHAMPS[k][0]


def game(match_id, *, platform="EUW1", region="EUROPE", version="16.19.712.1", picks=range(10), bans=(NONE, NONE),
         players=range(10), win=1, created=1_100_000, duration=1500, collected=2_000_000, n_dp=2, n_em=None,
         crawled_from="diamond_plus") -> dict:
    row = {
        "match_id": match_id, "platform": platform, "region": region, "game_creation": created,
        "game_version": version, "patch": ".".join(version.split(".")[:2]), "game_duration": duration,
        "blue_win": win, "blue_bans": json.dumps(list(bans[0])), "red_bans": json.dumps(list(bans[1])),
        "puuids": json.dumps([puuid(p) for p in players]), "n_diamond_plus": n_dp, "collected_at": collected,
        "n_emerald": n_em, "crawled_from": crawled_from,
    }
    for s, k in zip(SLOTS, picks):
        row[f"{s}_id"], row[s] = CHAMPS[k]
    return row


GAMES = [
    game("KR_1", platform="KR", region="ASIA", version="16.20.1.5", picks=range(2, 12), bans=([cid(0), -1, -1, -1, -1], NONE),
         players=[0, 1, *range(10, 18)], win=0, created=1_300_000),
    game("EUW1_10", bans=([BAN_ONLY, -1, cid(10), cid(11), -1], [cid(11), -1, -1, -1, BAN_ONLY]), created=1_100_000),
    game("EUW1_200", picks=reversed(range(10)), players=range(18, 28), created=1_150_000, duration=899,
         n_dp=8, n_em=3, crawled_from="emerald"),
    game("KR_3000", platform="KR", region="ASIA", version="16.9.5.1",
         bans=([cid(k) for k in range(10, 15)], [cid(k) for k in range(15, 20)]),
         players=range(28, 38), win=0, created=1_400_000, collected=1_400_100),
    game("NA1_5", platform="NA1", region="AMERICAS", players=range(38, 48), created=SINCE - 1_000, duration=900),
]
ROSTER = [("EUW1", puuid(0), "DIAMOND", "I", 50, 300, REFRESH["EUW1"]), ("KR", puuid(1), "MASTER", "I", 10, 200, SINCE),
          ("EUW1", puuid(99), "CHALLENGER", "I", 1000, 500, REFRESH["EUW1"]), ("KR", puuid(0), "DIAMOND", "II", 5, 40, REFRESH["KR"])]
PROGRESS = [("EUW1", puuid(0), 1_200_000, 1_200_000, 3), ("KR", puuid(1), 1_350_000, 1_350_000, 1),
            ("KR", puuid(99), None, 1_000_000, None)]
N_PLAYERS = 48


def make_db(path: Path, games=GAMES, roster=ROSTER, progress=PROGRESS) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    for row in games:
        conn.execute(f"INSERT INTO matches ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
    conn.executemany("INSERT INTO roster VALUES (?, ?, ?, ?, ?, ?, ?)", roster)
    conn.executemany("INSERT INTO progress VALUES (?, ?, ?, ?, ?)", progress)
    conn.executemany("INSERT INTO skipped VALUES (?, ?)", [("EUW1_7", "remake"), ("KR_8", "roles")])
    conn.executemany("INSERT INTO meta VALUES (?, ?)", [("since", str(SINCE))] + [
        (f"roster_refreshed:{p}", str(t)) for p, t in REFRESH.items()])
    conn.commit()
    conn.close()
    return path


def rows(db: Path) -> list[sqlite3.Row]:
    conn = connect(db)
    conn.row_factory = sqlite3.Row
    out = conn.execute("SELECT rowid, * FROM matches ORDER BY rowid").fetchall()
    conn.close()
    return out


def open_fields(root: Path) -> dict[str, np.ndarray]:
    return {name: dataset.load(name, root) for name, f in FIELDS.items() if f.known != "audit"}


def decode(fields: dict, codes: dict, i: int) -> dict:
    """Game i from the arrays, as plain values comparable with expected()."""
    f = {name: arr[i] for name, arr in fields.items() if name != "player_hash"}
    return {
        "rowid": int(f["rowid"]),
        **{name: codes[name][f[name]] for name in ("platform", "region", "patch", "version", "crawled_from")},
        **{name: int(f[name]) for name in ("game_creation", "duration", "blue_win", "n_diamond_plus", "n_emerald",
                                          "collected_at")},
        "champ": [codes["champion"][k] for k in f["champ"]],
        "bans": [None if k == NO_BAN else codes["champion"][k][0] for k in f["bans"]],
        "player_hash": [int(h) for h in fields["player_hash"][f["player"]]],
    }


def expected(row: sqlite3.Row) -> dict:
    """The same game straight from its SQLite row."""
    return {
        "rowid": row["rowid"], "platform": row["platform"], "region": row["region"], "patch": row["patch"],
        "version": row["game_version"], "crawled_from": row["crawled_from"], "game_creation": row["game_creation"],
        "duration": row["game_duration"], "blue_win": row["blue_win"], "n_diamond_plus": row["n_diamond_plus"],
        "n_emerald": -1 if row["n_emerald"] is None else row["n_emerald"], "collected_at": row["collected_at"],
        "champ": [[row[f"{s}_id"], row[s]] for s in SLOTS],
        "bans": [b if b > 0 else None for b in json.loads(row["blue_bans"]) + json.loads(row["red_bans"])],
        "player_hash": [puuid_hash(p) for p in json.loads(row["puuids"])],
    }
