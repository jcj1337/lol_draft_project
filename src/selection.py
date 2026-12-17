"""Q1's data: which games it analyses and which fields its models read (stage 1.2).

One observation is one game (D-030). Its record is o = (x, d, y): the context x = (platform, patch),
the draft d = ten champion codes, and the outcome y = blue_win. Slot k of `champ` belongs to side
SIDES[k // TEAM] and role ROLES[k % TEAM]: blue top, jungle, mid, adc, support, then red in the same
order. Each game is stored once, blue first. No swapped copies are ever stored: they would fit a
zero side term and shrink naive standard errors with no new evidence (docs/research/Q1.2.md §6).

The inclusion rule is duration >= MIN_DURATION and nothing else (D-031). Roles stay as recorded.
A pick is rare-role when its role holds under RARE_ROLE_SHARE of the champion's picks, and a
conventional draft is a game with none, ~rare_role(champ, role_counts(champ)).any(axis=1) (D-032).

Codes are categories, not quantities: code 118 is not "less than" code 119. The record holds exact
codes, and how a model parametrizes champions, roles and patches is stage 1.4's choice (D-033).
The context is server and patch; version and game_creation are metadata (D-034). No collected
field is an input (D-035). There is no new data file: this module, applied to the P0 arrays, is
the single definition of the selection and the inputs (D-036).
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

from src import dataset

MIN_DURATION = 900
TEAM = 5
SIDES = ("blue", "red")
ROLES = ("top", "jungle", "mid", "adc", "support")
RARE_ROLE_SHARE = 0.01

FIELD_USE: dict[str, str] = {
    "champ": "input", "platform": "input", "patch": "input",
    "blue_win": "target",
    "duration": "rule",
    **dict.fromkeys(("player", "game_creation", "rowid", "version", "n_diamond_plus", "n_emerald", "crawled_from"),
                    "metadata"),
    **{name: "metadata" for name, f in dataset.FIELDS.items() if f.known == "audit"},
    **dict.fromkeys(("region", "bans", "collected_at", "player_hash"), "unused"),
}
INPUTS = tuple(name for name, use in FIELD_USE.items() if use == "input")
TARGET = "blue_win"


class Games(NamedTuple):
    """Q1's record over the selected games, aligned rows in P0 rowid order.

    champ (N, 10) uint8 is the draft d. platform and patch, (N,) uint8 each, are the context x.
    blue_win (N,) int8 is the outcome y.
    """
    champ: np.ndarray
    platform: np.ndarray
    patch: np.ndarray
    blue_win: np.ndarray


def mask(root: Path = dataset.ROOT) -> np.ndarray:
    """True for each P0 row in Q1's selection. This is the whole inclusion rule."""
    return np.asarray(dataset.load("duration", root)) >= MIN_DURATION


def load(root: Path = dataset.ROOT, removed: bool = False) -> Games:
    """The selected games' inputs and target, read into memory. With removed=True, the games the
    rule removes instead: models are scored on them, never fitted (docs/research/Q1.3.md §11)."""
    keep = mask(root) != removed
    return Games(**{name: dataset.load(name, root)[keep] for name in INPUTS + (TARGET,)})


def swap(g: Games) -> Games:
    """The same games with the teams exchanged and the outcome flipped, context unchanged.

    A hypothetical record that checks the encoding. It adds no data and is never stored.
    """
    return g._replace(champ=np.roll(g.champ, TEAM, axis=1), blue_win=np.int8(1) - g.blue_win)


def role_counts(champ: np.ndarray, block: int = 1_000_000) -> np.ndarray:
    """Picks of each champion code in each role, both sides pooled, shape (len(ROLES), 256).

    No champion appears twice in a game, so a cell is also the number of games with that pick.
    """
    counts = np.zeros((len(ROLES), 256), dtype=np.int64)
    for start in range(0, len(champ), block):
        c = np.asarray(champ[start:start + block])
        for k in range(2 * TEAM):
            counts[k % TEAM] += np.bincount(c[:, k], minlength=256)
    return counts


def rare_role(champ: np.ndarray, counts: np.ndarray, threshold: float = RARE_ROLE_SHARE) -> np.ndarray:
    """True where a pick's role holds strictly under `threshold` of its champion's picks in `counts`.

    Shares come from pick counts, never outcomes. Pass counts over the whole selection,
    role_counts(load().champ): counts from a split would change which picks are rare.
    """
    rare = counts / np.maximum(counts.sum(axis=0), 1) < threshold
    out = np.empty(champ.shape, dtype=bool)
    for k in range(2 * TEAM):
        out[:, k] = rare[k % TEAM][champ[:, k]]
    return out
