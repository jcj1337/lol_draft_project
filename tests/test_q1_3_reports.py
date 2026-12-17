"""Q1.3's split manifest and coverage report (scripts/q1_3/), on synthetic builds. RealSplits runs only
where data/arrays and the committed outputs/q1_3/splits.json exist. tests/synthetic.py describes the
fixture games."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.p0.audit import audit
from scripts.q1_2.select import select
from scripts.q1_3 import coverage as coverage_report, splits as split_report
from src import dataset, selection, splits
from tests.synthetic import GAMES, game
from tests.test_selection import build_quietly

MANIFEST = Path("outputs/q1_3/splits.json")
MASK_CHECK = "selection mask SHA-256 equals the Q1.2 selection manifest"
# splits.designs() looks up every held-out server, so the fixture needs a VN2 game.
FIXTURE = GAMES + [game("VN2_1", platform="VN2", region="ASIA", players=range(48, 58))]
# The same ten players with the same picks in every game, so each id is its cells' only player.
PLANTED = [game(f"{s}_{i}", platform=s, win=(i // 4) % 2, created=1_100_000 + i)
           for i, s in enumerate(("KR", "EUW1", "VN2", "NA1") * 10)]


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()


class Reports(unittest.TestCase):
    games = FIXTURE

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = build_quietly(Path(cls._tmp.name), "arrays", cls.games)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.sel = select(cls.root, audit(cls.root))
        cls.splits = split_report.manifest(cls.root, cls.sel)
        cls.coverage = coverage_report.coverage(cls.root, cls.sel)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class Fixture(Reports):
    def test_folds_and_designs(self):
        self.assertEqual(self.splits["folds"]["sizes"], {"train": 5, "validation": 0, "test": 0},
                         "rowids 1, 2, 4, 5 and 6 all hash below 0.70")
        train = {x["design"]: x["train"] for x in self.splits["designs"]}
        self.assertEqual({name: train[name] for name in ("primary", "without_KR", "matched_KR", "without_EUW1", "without_VN2",
                                                         "without_NA1", "single_source_primary")},
                         {"primary": 5, "without_KR": 3, "matched_KR": 3, "without_EUW1": 4, "without_VN2": 4,
                          "without_NA1": 4, "single_source_primary": 5})

    def test_the_hashes_pin_the_module(self):
        h = self.splits["hashes"]
        rowid = dataset.load("rowid", self.root)[selection.mask(self.root)]
        self.assertEqual(h["fold_sha256"], sha(splits.folds(rowid)))
        self.assertEqual(h["reserved_ids_sha256"],
                         sha(splits.reserved_ids(dataset.load("player_hash", self.root)).astype(np.uint8)))
        self.assertEqual(set(h["subsample_sha256"]), {hex(k) for k in splits.SUBSAMPLE_KEYS})

    def test_only_the_brief_reproductions_fail_on_a_tiny_build(self):
        for name, r in (("splits", self.splits), ("coverage", self.coverage)):
            with self.subTest(report=name):
                self.assertEqual({h["check"]: h["ok"] for h in r["hard"]},
                                 {h["check"]: not h["check"].startswith("brief") for h in r["hard"]})
                self.assertGreaterEqual(sum(h["check"].startswith("brief") for h in r["hard"]), 4)

    def test_another_selection_fails_the_mask_check(self):
        r = split_report.manifest(self.root, {**self.sel, "mask_sha256": "0" * 64})
        self.assertFalse(next(h for h in r["hard"] if h["check"] == MASK_CHECK)["ok"])

    def test_ids_servers_and_crawls(self):
        c = self.coverage
        self.assertEqual({x["games"]: (x["ids"], x["crawled_ids"]) for x in c["degree"]["bands"] if x["ids"]},
                         {"1": (46, 0), "2-4": (2, 2)}, "ids 0 and 1 play KR_1 and EUW1_10 and are the crawled ones")
        self.assertEqual(c["regional"]["multi_server_ids"], 2)
        self.assertEqual({x["platform"]: (x["games"], x["multi_server_appearance_share"]) for x in c["regional"]["servers"]},
                         {"EUW1": (1, 0.2), "KR": (2, 0.1), "NA1": (1, 0.0), "VN2": (1, 0.0)})
        ns = c["namespaces"]
        self.assertEqual(ns["ids_per_source"], {"diamond_plus": 48, "emerald": 0},
                         "the only Emerald-crawled game, EUW1_200, is under 15 minutes")
        self.assertEqual(ns["games_without_crawled_id"], 3, "KR_3000, NA1_5 and VN2_1")

    def test_the_reports_render(self):
        for name, md in (("splits", split_report.render(self.splits)), ("coverage", coverage_report.render(self.coverage))):
            with self.subTest(report=name):
                self.assertIn("## Hard checks", md)
                self.assertIn("| NO |", md)


class Planted(Reports):
    games = PLANTED

    def test_folds(self):
        self.assertEqual(self.splits["folds"]["sizes"], {"train": 26, "validation": 3, "test": 11}, "rowids 1 to 40")

    def test_an_id_alone_in_its_cells_has_leverage_one(self):
        for pooling, cells in self.coverage["cells"].items():
            for name, x in cells.items():
                with self.subTest(pooling=pooling, cells=name):
                    self.assertEqual({k: x["leverage"][k] for k in ("mean", "p50", "max", "share_above_0.1")},
                                     {"mean": 1.0, "p50": 1.0, "max": 1.0, "share_above_0.1": 1.0})
                    self.assertEqual(x["cell_games"]["p50"], 26.0, "every train-fold game")
                    self.assertEqual(x["own_games"]["20-99"], 1.0)

    def test_no_test_player_is_unseen(self):
        ex = self.coverage["exposure"]
        self.assertEqual(ex["by_id"]["20-99"], 1.0)
        self.assertEqual(ex["unseen_per_test_game"]["distribution"], [11] + [0] * 10)

    def test_every_test_game_has_the_same_k(self):
        lpo = self.splits["leave_players_out"]
        self.assertEqual(sorted(lpo["test_k"])[-2:], [0, 11], "all games hold the same ten ids")
        self.assertEqual(lpo["train_clean"], 26 if lpo["test_k"][0] else 0)
        self.assertEqual(lpo["terms"], {"lane": 55, "cross_role": 220, "ally": 220})

    def test_player_sums_of_a_centred_statistic_vanish(self):
        self.assertAlmostEqual(self.coverage["inflation"]["outcome_centred_by_server"]["test"]["inflation"], -9.0,
                               msg="every test game holds the same ten ids, so (0 - 9 sum e^2) / sum e^2")


@unittest.skipUnless((dataset.ROOT / "manifest.json").exists() and MANIFEST.exists(), "needs data/arrays and outputs/q1_3/splits.json")
class RealSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.keep = selection.mask()

    def test_the_committed_fold_assignment(self):
        fold = splits.folds(np.asarray(dataset.load("rowid"))[self.keep])
        self.assertEqual(sha(fold), self.r["hashes"]["fold_sha256"])
        self.assertEqual(np.bincount(fold, minlength=3).tolist(), [8_013_207, 1_146_704, 2_290_465])
        self.assertEqual(self.r["folds"]["sizes"], {"train": 8_013_207, "validation": 1_146_704, "test": 2_290_465})

    def test_the_committed_reservation(self):
        reserved = splits.reserved_ids(np.asarray(dataset.load("player_hash")))
        self.assertEqual(sha(reserved.astype(np.uint8)), self.r["hashes"]["reserved_ids_sha256"])

    def test_the_committed_selection(self):
        self.assertEqual(sha(self.keep.astype(np.uint8)), self.r["selection"]["mask_sha256"])


if __name__ == "__main__":
    unittest.main()
