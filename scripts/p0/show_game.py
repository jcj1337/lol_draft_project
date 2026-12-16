"""Show one game's journey from its SQLite row into the P0 arrays and back out to an experiment.
This is the walkthrough in docs/research/P0.md.

    python -m scripts.p0.show_game               # the first EUW1 game with exactly one unused ban
    python -m scripts.p0.show_game --rowid 123
"""
import argparse
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np

from scripts.p0.build import DB, SLOTS, connect
from src import dataset
from src.dataset import FIELDS, NO_BAN, puuid_digest

DRAFT_FIELDS = [name for name, f in FIELDS.items() if f.known == "draft"]


def utc(t: int) -> str:
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def walkthrough_row() -> int:
    platform, bans = dataset.load("platform"), dataset.load("bans")
    euw1 = dataset.codes()["platform"].index("EUW1")
    for start in range(0, len(platform), 100_000):
        block = (np.asarray(platform[start:start + 100_000]) == euw1) & \
                ((np.asarray(bans[start:start + 100_000]) == NO_BAN).sum(axis=1) == 1)
        if block.any():
            return start + int(np.argmax(block))
    raise SystemExit("no such game")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rowid", type=int)
    args = ap.parse_args()
    codes = dataset.codes()
    rowids = dataset.load("rowid")
    i = int(np.searchsorted(rowids, args.rowid)) if args.rowid else walkthrough_row()
    rowid = int(rowids[i])

    conn = connect(DB)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT rowid, * FROM matches WHERE rowid = ?", (rowid,)).fetchone()
    conn.close()

    print(f"1. The SQLite row (rowid {rowid}, match {row['match_id']})\n")
    for col in ("platform", "region", "game_creation", "game_version", "patch", "game_duration", "blue_win",
                "n_diamond_plus", "n_emerald", "crawled_from", "collected_at"):
        print(f"   {col:15s} {row[col]!r}")
    print(f"   {'champions':15s} " + ", ".join(f"{s}={row[s]}({row[s + '_id']})" for s in SLOTS))
    print(f"   {'blue_bans':15s} {row['blue_bans']}")
    print(f"   {'red_bans':15s} {row['red_bans']}")
    puuids = json.loads(row["puuids"])
    print(f"   {'puuids':15s} 10 strings of 78 characters, the first {puuids[0][:20]}...\n")

    print(f"2. The same game at row {i:,} of the arrays (row = position in rowid order)\n")
    for name in FIELDS:
        if FIELDS[name].known != "audit" and name != "player_hash":
            value = dataset.load(name)[i]
            print(f"   {name:15s} {np.asarray(value).tolist()!r:60s} {FIELDS[name].known}")

    print("\n3. Decoding the codes with the manifest's code tables\n")
    champ, bans = dataset.load("champ")[i], dataset.load("bans")[i]
    print("   champ  " + ", ".join(f"{k}->{codes['champion'][k][1]}" for k in champ))
    print("   bans   " + ", ".join("255->no ban" if k == NO_BAN else f"{k}->{codes['champion'][k][1]}" for k in bans))
    for name in ("patch", "platform", "region", "crawled_from"):
        k = int(dataset.load(name)[i])
        print(f"   {name:8s} {k}->{codes[name][k]}")
    print(f"   game_creation {int(dataset.load('game_creation')[i])} is {utc(dataset.load('game_creation')[i])}")

    print("\n4. One player: PUUID -> BLAKE2b digest -> 64-bit hash -> position in player_hash = player id\n")
    digest = puuid_digest(puuids[0])
    h = int.from_bytes(digest[:8], "little")
    player_hash = dataset.load("player_hash")
    pid = int(np.searchsorted(player_hash, h))
    print(f"   digest bytes 0-7 {digest[:8].hex()}  as uint64 {h}")
    print(f"   player_hash[{pid}] == {int(player_hash[pid])}, and the arrays store player[{i}, 0] = {int(dataset.load('player')[i, 0])}")
    games_of_player = int((np.asarray(dataset.load("player")) == pid).sum())
    print(f"   this player appears in {games_of_player} games in the whole dataset")

    print("\n5. How an experiment reads it: inputs by `known` class, without loading 11.6M rows into RAM\n")
    print(f"   draft fields, usable as model inputs: {DRAFT_FIELDS}")
    patch, y = dataset.load("patch"), dataset.load("blue_win")
    same_patch = np.flatnonzero(np.asarray(patch) == patch[i])
    print(f"   games on this game's patch {codes['patch'][patch[i]]}: {len(same_patch):,}")
    blue_top = np.asarray(dataset.load("champ")[:, 0])[same_patch]
    wins = np.asarray(y)[same_patch]
    games = np.bincount(blue_top, minlength=len(codes["champion"]))
    won = np.bincount(blue_top, weights=wins, minlength=len(codes["champion"]))
    k = int(champ[0])
    print(f"   a counting model in three lines: blue-top {codes['champion'][k][1]} on this patch won "
          f"{won[k]:,.0f} of {games[k]:,} games ({won[k] / games[k]:.2%})")


if __name__ == "__main__":
    main()
