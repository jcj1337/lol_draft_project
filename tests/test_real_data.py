"""Local only: the real arrays against drafts.sqlite. Skipped when either is missing, as in CI.

Rather than a random sample, it checks one game per partition and per boundary of the real data,
so a failure names the class of game that broke. `python -m scripts.p0.audit` checks the full data.
"""
import sqlite3
import unittest

import numpy as np

from scripts.p0.audit import MERGE_BOUNDARY
from scripts.p0.build import DB, connect
from src import dataset
from src.dataset import FIELDS, NO_BAN
from tests.synthetic import decode, expected, open_fields

AVAILABLE = (dataset.ROOT / "manifest.json").exists() and DB.exists()


def chosen_games(f: dict, codes: dict) -> dict[str, int]:
    """Row positions keyed by why each was chosen."""
    rowid, created, duration = np.asarray(f["rowid"]), np.asarray(f["game_creation"]), np.asarray(f["duration"])
    n_bans = (np.asarray(f["bans"]) != NO_BAN).sum(axis=1)
    last_before_merge = int(np.searchsorted(rowid, MERGE_BOUNDARY, side="right")) - 1
    picks = {
        "first row": 0, "last row": len(rowid) - 1,
        "last row before the Emerald merge": last_before_merge, "first row after the Emerald merge": last_before_merge + 1,
        "earliest game": int(created.argmin()), "latest game": int(created.argmax()),
        "shortest game": int(duration.argmin()), "longest game": int(duration.argmax()),
        "fewest bans": int(n_bans.argmin()), "most bans": int(n_bans.argmax()),
    }
    patch, source, platform = np.asarray(f["patch"]), np.asarray(f["crawled_from"]), np.asarray(f["platform"])
    for p, patch_name in enumerate(codes["patch"]):
        for c, source_name in enumerate(codes["crawled_from"]):
            rows = np.flatnonzero((patch == p) & (source == c))
            if len(rows):
                picks[f"first {patch_name} {source_name} game"] = int(rows[0])
                picks[f"last {patch_name} {source_name} game"] = int(rows[-1])
    for k, name in enumerate(codes["platform"]):
        picks[f"first {name} game"] = int(np.argmax(platform == k))
    return picks


@unittest.skipUnless(AVAILABLE, "needs data/arrays and data/collector/drafts.sqlite")
class RealArraysMatchTheDatabase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields, cls.codes = open_fields(dataset.ROOT), dataset.codes(dataset.ROOT)
        cls.picks = chosen_games(cls.fields, cls.codes)
        ids = sorted({int(cls.fields["rowid"][i]) for i in cls.picks.values()})
        conn = connect(DB)
        conn.row_factory = sqlite3.Row
        cls.rows = {r["rowid"]: r for r in conn.execute(
            f"SELECT rowid, * FROM matches WHERE rowid IN ({','.join('?' * len(ids))})", ids)}
        conn.close()

    def test_each_chosen_game_round_trips(self):
        for why, i in self.picks.items():
            with self.subTest(game=why, row=i):
                row = self.rows[int(self.fields["rowid"][i])]
                self.assertEqual(decode(self.fields, self.codes, i), expected(row))

    def test_the_manifest_matches_the_registry(self):
        m = dataset.manifest()
        self.assertIsNone(m["limit"], "data/arrays is a full build")
        self.assertEqual({k: v["dtype"] for k, v in m["arrays"].items()}, {k: f.dtype for k, f in FIELDS.items()})
        self.assertEqual(m["checks"], dict.fromkeys(m["checks"], 0))


if __name__ == "__main__":
    unittest.main()
