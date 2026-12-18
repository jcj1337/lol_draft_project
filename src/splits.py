"""Q1's splits (stage 1.3): which selected games each fit reads and which games score it.

Every assignment is a keyed hash, never a random generator. u(x, key) is SplitMix64 applied to
x XOR SplitMix64(key), scaled to [0, 1). It depends only on the value and the key, not on array
order, the numpy version, the platform or PYTHONHASHSEED (docs/research/Q1.3.md §14). No split is
stored: this module applied to the P0 arrays is the split, and outputs/q1_3/splits.json pins it
with hashes (D-039, D-040, D-041 and D-044).

- Folds. A selected game goes to train if u(rowid, FOLD_KEY) < 0.70, to validation if it is below
  0.80, and to test otherwise.
- Reserved ids. A player id is reserved if u(player_hash, RESERVE_KEY) < RESERVE_SHARE. The
  leave-players-out fit never reads a game that holds one. Counting models repeat the readout under
  each of RESERVE_KEYS and average the slopes (OD-14). Reservation holds per id, not per
  person: the Diamond+ and Emerald crawls share no player id, so one person can hold one id in
  each crawl (Q1.3 §3.5).
- Nested subsamples. subsample() keeps the n games of a pool with the smallest u(rowid, key). For
  a fixed key the subsample of size n lies inside every larger one. Another key gives another
  nested sequence, which is what a seed means for a counting model (Q1.3 §9.3).
- Designs. designs() returns every fit stage 1.3 defines, with the games it trains on, tunes on
  and is scored on. Each exclusion is written there and nowhere else.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

from src import dataset, selection

FOLDS = ("train", "validation", "test")
TRAIN, VALIDATION, TEST = range(len(FOLDS))
FOLD_BOUNDS = (0.70, 0.80)
FOLD_KEY = 0x513A
RESERVE_KEY = 0x91A7E
RESERVE_KEYS = (RESERVE_KEY, 0x91A7F, 0x91A80)
RESERVE_SHARE = 0.02
SUBSAMPLE_KEYS = (0x5EED1, 0x5EED2, 0x5EED3)
HELD_OUT_SERVERS = ("KR", "EUW1", "VN2", "NA1")
SINGLE_SOURCE = "diamond_plus"


class Split(NamedTuple):
    """Q1's split metadata, one row per selected game in selection.load() order.

    fold (N,) uint8 is TRAIN, VALIDATION or TEST. reserved (N,) uint8 is k, the number of reserved
    ids among the game's ten players. rowid (N,) int64 keys nested subsamples. platform and source
    (N,) uint8 are the server and crawled_from codes. None of these is a model input.
    """
    fold: np.ndarray
    reserved: np.ndarray
    rowid: np.ndarray
    platform: np.ndarray
    source: np.ndarray


class Design(NamedTuple):
    """One fit: the games whose outcomes it trains on (the baseline included), the games it may
    tune, stop or calibrate on, and the games that score it. Boolean masks over selected games."""
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def _splitmix64(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def unit(x: np.ndarray, key: int) -> np.ndarray:
    """u(x, key) in [0, 1) for each non-negative integer in x, float64 with 53 random bits."""
    salt = _splitmix64(np.array([key], dtype=np.uint64))[0]
    bits = _splitmix64(np.asarray(x).astype(np.uint64) ^ salt) >> np.uint64(11)
    return bits.astype(np.float64) * 2.0**-53


def folds(rowid: np.ndarray, key: int = FOLD_KEY) -> np.ndarray:
    """TRAIN, VALIDATION or TEST for each game, uint8."""
    return np.searchsorted(np.array(FOLD_BOUNDS), unit(rowid, key), side="right").astype(np.uint8)


def reserved_ids(player_hash: np.ndarray, share: float = RESERVE_SHARE, key: int = RESERVE_KEY) -> np.ndarray:
    """True for each reserved player id, indexed by dense id like player_hash."""
    return unit(player_hash, key) < share


def reserved_count(player: np.ndarray, reserved: np.ndarray) -> np.ndarray:
    """k for each game: how many of its ten player ids are reserved, uint8. One column at a time,
    so a memory-mapped (N, 10) player array is never read whole."""
    k = np.zeros(len(player), dtype=np.uint8)
    for j in range(player.shape[1]):
        k += reserved[np.asarray(player[:, j])]
    return k


def subsample(rowid: np.ndarray, pool: np.ndarray, n: int, key: int = SUBSAMPLE_KEYS[0]) -> np.ndarray:
    """The n games of pool with the smallest u(rowid, key), as a mask like pool. Nested in n."""
    idx = np.flatnonzero(pool)
    if not 0 <= n <= len(idx):
        raise ValueError(f"cannot take {n} games from a pool of {len(idx)}")
    keep = np.zeros(len(pool), dtype=bool)
    keep[idx[np.argsort(unit(rowid[idx], key), kind="stable")[:n]]] = True
    return keep


def load(root: Path = dataset.ROOT, share: float = RESERVE_SHARE) -> Split:
    """The split of Q1's selected games, from the P0 arrays."""
    keep = selection.mask(root)
    rowid = np.asarray(dataset.load("rowid", root))[keep]
    reserved = reserved_ids(np.asarray(dataset.load("player_hash", root)), share)
    k = reserved_count(dataset.load("player", root), reserved)[keep]
    return Split(fold=folds(rowid), reserved=k, rowid=rowid,
                 platform=np.asarray(dataset.load("platform", root))[keep],
                 source=np.asarray(dataset.load("crawled_from", root))[keep])


def _is(values: np.ndarray, names: list, name: str) -> np.ndarray:
    """values == the code of name, all False when the code table has no such name (a small build)."""
    return values == names.index(name) if name in names else np.zeros(len(values), dtype=bool)


def designs(split: Split, codes: dict[str, list]) -> dict[str, Design]:
    """Every fit stage 1.3 defines, by name (Q1.3 §4). codes is dataset.codes().

    primary                     the train fold; scored on the test fold (D-039)
    leave_players_out           M-: no game with a reserved id anywhere it fits; scored on every
                                test game, paired with primary (Q1.3 §4.2)
    without_<S>, matched_<S>    leave one server out for S in HELD_OUT_SERVERS, and a subsample of
                                the train fold of the same size; both scored on S's test games
    single_source_primary,      primary and leave_players_out inside the Diamond+-crawled games,
    single_source_leave_players_out    where no id has a second id in the other crawl
    """
    train, validation, test = (split.fold == f for f in (TRAIN, VALIDATION, TEST))
    clean = split.reserved == 0
    source = _is(split.source, codes["crawled_from"], SINGLE_SOURCE)
    out = {
        "primary": Design(train, validation, test),
        "leave_players_out": Design(train & clean, validation & clean, test),
    }
    for name in HELD_OUT_SERVERS:
        server = _is(split.platform, codes["platform"], name)
        out[f"without_{name}"] = Design(train & ~server, validation & ~server, test & server)
        out[f"matched_{name}"] = Design(subsample(split.rowid, train, int((train & ~server).sum())),
                                        subsample(split.rowid, validation, int((validation & ~server).sum())),
                                        test & server)
    out["single_source_primary"] = Design(train & source, validation & source, test & source)
    out["single_source_leave_players_out"] = Design(train & source & clean, validation & source & clean, test & source)
    return out
