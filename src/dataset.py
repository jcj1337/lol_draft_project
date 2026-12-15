"""Read the frozen arrays built from data/collector/drafts.sqlite (stage P0).

Build them with `python -m scripts.p0.build`. Each field is one .npy file in data/arrays/,
opened as a read-only memory map, so loading costs almost no RAM until the data is read.

Per-game fields have one row per game, in SQLite rowid order. Rowid order is collection
order, not time order: sort by `game_creation` for time.

`FIELDS` records, for every field, when its value became known:
  draft      known when champion select ends; usable as a model input
  identity   who the players are; whether models may use it is decided per stage
  result     known only after the game; a target, never an input
  collected  recorded by the collector days or weeks after the game (see roadmap OD-8)
  audit      collector bookkeeping; never a model input (roadmap D-012)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path("data/arrays")
NO_BAN = 255


class Field(NamedTuple):
    dtype: str
    known: str
    doc: str


FIELDS: dict[str, Field] = {
    # one row per game
    "champ": Field("uint8", "draft", "Champion code per slot: blue top, jg, mid, adc, sup, then red in the same order. Decode with codes['champion']."),
    "bans": Field("uint8", "draft", "Banned champion codes: blue's 5 bans, then red's 5, each in pickTurn order. 255 (NO_BAN) is an unused ban."),
    "patch": Field("uint8", "draft", "Patch code, e.g. '16.19'. codes['patch']."),
    "version": Field("uint16", "draft", "Full game version code. codes['version']."),
    "platform": Field("uint8", "draft", "Server code, e.g. 'EUW1'. codes['platform']."),
    "region": Field("uint8", "draft", "Routing region code, e.g. 'EUROPE'. codes['region']."),
    "game_creation": Field("int64", "draft", "Unix seconds when the game was created."),
    "player": Field("uint32", "identity", "Dense player id per slot, same columns as champ. Indexes player_hash."),
    "blue_win": Field("int8", "result", "1 if blue won, else 0."),
    "duration": Field("int32", "result", "Game length in seconds."),
    "n_diamond_plus": Field("int8", "collected", "Players in the game on the Diamond+ ladder when the game was stored, not when it was played."),
    "n_emerald": Field("int8", "collected", "Players on the Emerald ladder when stored. -1 where that ladder was not downloaded (every Diamond+-crawled game)."),
    "crawled_from": Field("uint8", "collected", "Ladder whose crawl found the game. codes['crawled_from']."),
    "collected_at": Field("int64", "collected", "Unix seconds when the game was stored."),
    "rowid": Field("int64", "collected", "SQLite rowid of the game, to go back to the source row."),
    # one row per player, indexed by the dense player id
    "player_hash": Field("uint64", "identity", "BLAKE2b hash of each player's PUUID (puuid_hash), sorted. A player's id is its position here."),
    # collector bookkeeping, one row per table row
    "roster_hash": Field("uint64", "audit", "puuid_hash of each roster row (the Diamond+ ladder at its last refresh)."),
    "roster_player": Field("int64", "audit", "Dense player id of each roster row, -1 if the player is in no game."),
    "roster_platform": Field("uint8", "audit", "codes['platform']."),
    "roster_tier": Field("uint8", "audit", "Tier at the last refresh, not at game time. codes['tier']."),
    "roster_division": Field("uint8", "audit", "codes['division']."),
    "roster_lp": Field("int32", "audit", "League points at the last refresh, -1 if missing."),
    "roster_games": Field("int32", "audit", "Season games at the last refresh, -1 if missing."),
    "roster_seen_at": Field("int64", "audit", "Unix seconds of the last refresh that listed the player."),
    "progress_hash": Field("uint64", "audit", "puuid_hash of each crawled player."),
    "progress_player": Field("int64", "audit", "Dense player id of each crawled player, -1 if the player is in no game."),
    "progress_platform": Field("uint8", "audit", "codes['platform']."),
    "progress_crawled_until": Field("int64", "audit", "Start of the player's last completed crawl, -1 if none. Their history is complete only up to here."),
    "progress_last_attempt": Field("int64", "audit", "Unix seconds of the last crawl attempt."),
    "progress_found": Field("int32", "audit", "Match ids listed by the last crawl only, -1 if it failed."),
}


def puuid_digest(puuid: str) -> bytes:
    """12-byte BLAKE2b digest. Bytes 0-7 are the player hash, bytes 8-11 a collision check."""
    return hashlib.blake2b(puuid.encode(), digest_size=12).digest()


def puuid_hash(puuid: str) -> int:
    return int.from_bytes(puuid_digest(puuid)[:8], "little")


def load(name: str, root: Path = ROOT, audit: bool = False) -> np.ndarray:
    """Open one field as a read-only memory map."""
    field = FIELDS[name]
    if field.known == "audit" and not audit:
        raise ValueError(f"{name} is collector bookkeeping and never a model input (D-012); pass audit=True to read it")
    return np.load(Path(root) / f"{name}.npy", mmap_mode="r")


def manifest(root: Path = ROOT) -> dict:
    return json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))


def codes(root: Path = ROOT) -> dict[str, list]:
    """Code tables: codes['champion'][k] is [riot_id, name] for champion code k, and so on."""
    return manifest(root)["codes"]
