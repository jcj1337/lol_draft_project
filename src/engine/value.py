"""The value model: a draft's log-odds for blue, the change each candidate would make, and the terms behind both
(docs/ENGINE_ARCHITECTURE.md §2, §4 and §6). It reads one artifact and knows nothing of bans, turns or users.

    from src.engine import artifact, value
    model = value.PairwiseModel(artifact.load_selected())
    d = model.draft({"blue mid": "Vex", "red mid": "Yasuo"}, patch="16.23", server="EUW1")
    model.probability(d); model.candidates(d, "blue adc"); model.terms(d)

log-odds = baseline(server) + slope x (strengths + pairs), over the visible picks, both read at the draft's patch (a
format-1 artifact has the same pairs on every patch). Swapping the teams negates everything
but the baseline. An open slot adds nothing, which in the artifact's gauge is about an average pick. All numbers are
associations in past games, never the effect of making a pick.

A pair nobody played still has a value. The gauge moves each champion's average pair effect into its strength, and an
unplayed pair gives that average back, so its term is evidence about the two champions and not about the pair. support()
and Term.games say 0 for it, and whatever shows terms to a player must say so.
"""
from __future__ import annotations

from typing import Mapping, NamedTuple, Protocol

import numpy as np

from src.engine.artifact import ROLES, Artifact

SLOTS = tuple(f"{side} {role}" for side in ("blue", "red") for role in ROLES)
N_SLOTS = len(SLOTS)


class Draft(NamedTuple):
    """Ten slots in SLOTS order, each a champion code or None, with a patch code and a server code or None."""
    picks: tuple[int | None, ...]
    patch: int
    server: int | None = None


class Term(NamedTuple):
    """One contribution to blue's log-odds. games is None for the baseline, shared None without shared structure."""
    kind: str
    slots: tuple[str, ...]
    champions: tuple[str, ...]
    value: float
    games: int | None = None
    se: float | None = None
    shared: float | None = None


class Support(NamedTuple):
    """Per champion for one slot: training games in the role over all patches, on this patch, the fewest games behind any
    of its pairs with the visible picks (role games when none is visible), how many of those pairs were never played,
    and the approximate standard error of candidates()."""
    role_games: np.ndarray
    patch_games: np.ndarray
    fewest_pair_games: np.ndarray
    unseen_pairs: np.ndarray
    se: np.ndarray


class ValueModel(Protocol):
    version: str

    def log_odds(self, draft: Draft) -> float: ...
    def candidates(self, draft: Draft, slot: int | str) -> np.ndarray: ...
    def terms(self, draft: Draft) -> list[Term]: ...
    def support(self, draft: Draft, slot: int | str) -> Support: ...


def _plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def _pair_terms(role_pairs) -> list[tuple[int, int, int, float]]:
    """(i, j, g, sign) of the 45 pairs: slot i reads table g's row, slot j its column, sign + when i is blue."""
    out = []
    for g, rp in enumerate(role_pairs):
        a, b = ROLES.index(rp["first"]), ROLES.index(rp["second"])
        if a == b:
            out.append((a, 5 + a, g, 1.0))
        elif rp["enemy"]:
            out += [(a, 5 + b, g, 1.0), (5 + a, b, g, -1.0)]
        else:
            out += [(a, b, g, 1.0), (5 + a, 5 + b, g, -1.0)]
    return out


class PairwiseModel:
    """The value model of any additive pairwise artifact (LR3, M5.1, M5.2, M5.2F, and the format-2 blends of M6)."""

    def __init__(self, art: Artifact):
        m = art.manifest
        self.manifest, self.version, self.slope = m, m["version"], float(m["calibration"]["slope"])
        self.champions = [c["name"] for c in m["champions"]]
        self.patches, self.servers = list(m["patches"]), list(m["servers"])
        self._codes = {_plain(alias): i for i, c in enumerate(m["champions"]) for alias in (c["key"], c["name"])}
        self._baseline = np.asarray(m["baseline"]["log_odds_by_server"], dtype=np.float64)
        self._unknown_server = float(m["baseline"]["unknown_server"])
        self._S, self._T = art.strength.astype(np.float64), art.pairs.astype(np.float64)
        self._shared = None if art.shared is None else art.shared.astype(np.float64)
        self._NS, self._NT = art.strength_support, art.support
        self._role_games = art.strength_support.sum(0, dtype=np.int64)
        self._lambda_s, self._lambda_t = float(m["penalties"]["strength"]), np.asarray(m["penalties"]["pair"], dtype=np.float64)
        self._pairs = _pair_terms(m["role_pairs"])
        self._partners = [[(j, g, sign, True) if i == s else (i, g, sign, False) for i, j, g, sign in self._pairs if s in (i, j)]
                          for s in range(N_SLOTS)]

    @staticmethod
    def _at(tables: np.ndarray | None, patch: int) -> np.ndarray | None:
        """(G, K, K) pair tables of one patch; a format-1 artifact has no patch axis."""
        return tables if tables is None or tables.ndim == 3 else tables[patch]

    # Input.

    def champion(self, name: str) -> int:
        try:
            return self._codes[_plain(name)]
        except KeyError:
            raise ValueError(f"unknown champion {name!r}; this model knows {len(self.champions)} champions of patches "
                             f"{self.patches[0]} to {self.patches[-1]}") from None

    @staticmethod
    def slot(slot: int | str) -> int:
        if isinstance(slot, str):
            if slot not in SLOTS:
                raise ValueError(f"unknown slot {slot!r}; expected one of {SLOTS}")
            return SLOTS.index(slot)
        if not 0 <= slot < N_SLOTS:
            raise ValueError(f"slot {slot} is outside 0 to {N_SLOTS - 1}")
        return int(slot)

    def draft(self, picks: Mapping[int | str, int | str], patch: str, server: str | None = None) -> Draft:
        """A Draft from champion names or codes by slot name or number. Raises ValueError for an unknown champion, slot,
        patch or server and for a champion picked twice. server None uses the average server's baseline."""
        if patch not in self.patches:
            raise ValueError(f"patch {patch!r} is outside the model, which describes {self.patches}")
        if server is not None and server not in self.servers:
            raise ValueError(f"unknown server {server!r}; expected one of {self.servers} or None")
        board: list[int | None] = [None] * N_SLOTS
        for where, who in picks.items():
            board[self.slot(where)] = self.champion(who) if isinstance(who, str) else int(who)
        out = Draft(tuple(board), self.patches.index(patch), None if server is None else self.servers.index(server))
        self._validate(out)
        return out

    def _validate(self, d: Draft) -> None:
        chosen = [c for c in d.picks if c is not None]
        if len(d.picks) != N_SLOTS:
            raise ValueError(f"a draft has {N_SLOTS} slots, got {len(d.picks)}")
        if len(set(chosen)) != len(chosen):
            raise ValueError("a champion is picked twice")
        if any(not 0 <= c < len(self.champions) for c in chosen):
            raise ValueError("a champion code is outside the model")
        if not 0 <= d.patch < len(self.patches) or d.server is not None and not 0 <= d.server < len(self.servers):
            raise ValueError("the patch or server code is outside the model")

    # Scoring.

    def baseline(self, server: int | None) -> float:
        return self._unknown_server if server is None else float(self._baseline[server])

    def log_odds(self, draft: Draft) -> float:
        self._validate(draft)
        c, total, T = draft.picks, 0.0, self._at(self._T, draft.patch)
        for s, who in enumerate(c):
            if who is not None:
                total += (1.0 if s < 5 else -1.0) * self._S[draft.patch, s % 5, who]
        for i, j, g, sign in self._pairs:
            if c[i] is not None and c[j] is not None:
                total += sign * T[g, c[i], c[j]]
        return self.baseline(draft.server) + self.slope * float(total)

    def probability(self, draft: Draft) -> float:
        return float(1.0 / (1.0 + np.exp(-self.log_odds(draft))))

    def candidates(self, draft: Draft, slot: int | str) -> np.ndarray:
        """(K,) the change in blue's log-odds from each champion in slot, given the other visible picks; whoever holds the
        slot is ignored. NaN for a champion visible in another slot. For a red slot a good pick is negative."""
        self._validate(draft)
        s = self.slot(slot)
        out, T = (1.0 if s < 5 else -1.0) * self._S[draft.patch, s % 5], self._at(self._T, draft.patch)
        for other, g, sign, row in self._partners[s]:
            who = draft.picks[other]
            if who is not None:
                out = out + sign * (T[g, :, who] if row else T[g, who])
        out = self.slope * out
        out[[c for j, c in enumerate(draft.picks) if j != s and c is not None]] = np.nan
        return out

    def support(self, draft: Draft, slot: int | str) -> Support:
        self._validate(draft)
        s = self.slot(slot)
        r = s % 5
        patch_games = self._NS[draft.patch, r].astype(np.int64)
        fewest, unseen = self._role_games[r].copy(), np.zeros(len(self.champions), dtype=np.int64)
        var = 1.0 / (patch_games / 4 + self._lambda_s)
        for other, g, _, row in self._partners[s]:
            who = draft.picks[other]
            if who is not None:
                n = (self._NT[g, :, who] if row else self._NT[g, who]).astype(np.int64)
                fewest = np.minimum(fewest, n)
                unseen += n == 0
                var = var + 1.0 / (n / 4 + self._lambda_t[g])
        return Support(self._role_games[r].copy(), patch_games, fewest, unseen, self.slope * np.sqrt(var))

    def terms(self, draft: Draft) -> list[Term]:
        """The baseline, one strength term per visible pick and one pair term per visible pair. Their values add up to
        log_odds(draft)."""
        self._validate(draft)
        c, names = draft.picks, self.champions
        T, shared = self._at(self._T, draft.patch), self._at(self._shared, draft.patch)
        out = [Term("baseline", (), (), self.baseline(draft.server))]
        for s, who in enumerate(c):
            if who is not None:
                n = int(self._NS[draft.patch, s % 5, who])
                out.append(Term("strength", (SLOTS[s],), (names[who],), float((self.slope if s < 5 else -self.slope) * self._S[draft.patch, s % 5, who]),
                                n, self.slope * (n / 4 + self._lambda_s) ** -0.5))
        for i, j, g, sign in self._pairs:
            if c[i] is not None and c[j] is not None:
                n = int(self._NT[g, c[i], c[j]])
                k = self.slope * sign
                out.append(Term("pair", (SLOTS[i], SLOTS[j]), (names[c[i]], names[c[j]]), float(k * T[g, c[i], c[j]]), n,
                                self.slope * float(n / 4 + self._lambda_t[g]) ** -0.5,
                                None if shared is None else float(k * shared[g, c[i], c[j]])))
        return out

    def log_odds_many(self, picks: np.ndarray, patch: np.ndarray, server: np.ndarray) -> np.ndarray:
        """log_odds of complete drafts: picks (n, 10), patch (n,) and server (n,) codes."""
        c, p = np.asarray(picks, dtype=np.intp), np.asarray(patch, dtype=np.intp)
        total = np.zeros(len(c))
        for s in range(N_SLOTS):
            total += (1.0 if s < 5 else -1.0) * self._S[p, s % 5, c[:, s]]
        for i, j, g, sign in self._pairs:
            total += sign * (self._T[g, c[:, i], c[:, j]] if self._T.ndim == 3 else self._T[p, g, c[:, i], c[:, j]])
        return self._baseline[np.asarray(server, dtype=np.intp)] + self.slope * total


def self_check(model: PairwiseModel, vectors: dict) -> float:
    """The largest probability difference between model and the artifact's own test vectors."""
    z = model.log_odds_many(np.array(vectors["picks"]), np.array(vectors["patch"]), np.array(vectors["server"]))
    return float(np.max(np.abs(1 / (1 + np.exp(-z)) - 1 / (1 + np.exp(-np.array(vectors["log_odds"]))))))
