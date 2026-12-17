"""Q1's splits (stage 1.3): the keyed hash against a pure-Python SplitMix64, fold and reservation
shares, reserved counts, nested subsamples, the leakage invariants of every design on synthetic
games with heavy-tailed player activity, splits.load() on the synthetic build, and the short games
that selection.load(removed=True) returns. Synthetic data only."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import dataset, selection, splits
from src.splits import FOLD_BOUNDS, FOLD_KEY, HELD_OUT_SERVERS, RESERVE_KEY, RESERVE_SHARE, TEST, TRAIN, VALIDATION
from tests.test_selection import build_quietly

M64 = 2**64
GOLDEN = 0x9E3779B97F4A7C15
CODES = {"platform": ["BR1", "EUN1", "EUW1", "JP1", "KR", "LA1", "ME1", "NA1", "OC1", "RU", "TR1", "TW2", "VN2"],
         "crawled_from": ["emerald", "diamond_plus"]}


def splitmix64(z: int) -> int:
    """SplitMix64's output when its state is z before the increment, in Python integers."""
    z = (z + GOLDEN) % M64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 % M64
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB % M64
    return z ^ (z >> 31)


def reference_unit(x: int, key: int) -> float:
    return (splitmix64(x ^ splitmix64(key)) >> 11) * 2.0**-53


def reference_fold(u: float) -> int:
    return TRAIN if u < FOLD_BOUNDS[0] else VALIDATION if u < FOLD_BOUNDS[1] else TEST


def binomial_tolerance(n: int, p: float, sigmas: float = 4.0) -> float:
    return sigmas * np.sqrt(n * p * (1 - p))


class KeyedHash(unittest.TestCase):
    def test_splitmix64_gives_the_published_outputs_for_seed_0(self):
        published = [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4]
        self.assertEqual([splitmix64(0), splitmix64(GOLDEN)], published, "the reference itself")
        self.assertEqual(splits._splitmix64(np.array([0, GOLDEN], dtype=np.uint64)).tolist(), published)

    def test_unit_equals_the_reference_on_random_values_and_keys(self):
        rng = np.random.default_rng(1)
        x = rng.integers(0, M64, size=500, dtype=np.uint64)
        for key in [0, FOLD_KEY, RESERVE_KEY, *rng.integers(0, M64, size=3, dtype=np.uint64).tolist()]:
            with self.subTest(key=hex(key)):
                np.testing.assert_array_equal(splits.unit(x, key), [reference_unit(int(v), key) for v in x])

    def test_unit_is_uniform_on_0_1(self):
        u = splits.unit(np.arange(1_000_000), FOLD_KEY)
        self.assertEqual(u.dtype, np.float64)
        self.assertTrue(u.min() >= 0.0 and u.max() < 1.0, "inside [0, 1)")
        counts = np.bincount((u * 10).astype(int), minlength=10)
        self.assertLess(np.abs(counts - 100_000).max(), binomial_tolerance(1_000_000, 0.1), "each tenth holds a tenth")

    def test_unit_depends_only_on_the_value_and_the_key(self):
        rng = np.random.default_rng(2)
        x = rng.integers(0, 2**62, size=1_000)
        order = rng.permutation(len(x))
        u = splits.unit(x, FOLD_KEY)
        np.testing.assert_array_equal(splits.unit(x[order], FOLD_KEY), u[order], "permuting inputs permutes outputs")
        np.testing.assert_array_equal(splits.unit(x.astype(np.uint64), FOLD_KEY), u, "int64 and uint64 give the same u")
        np.testing.assert_array_equal(splits.unit(x.tolist(), FOLD_KEY), u, "a list gives the same u")


class Folds(unittest.TestCase):
    def test_fold_shares_are_70_10_20(self):
        n = 1_000_000
        counts = np.bincount(splits.folds(np.arange(1, n + 1)), minlength=3)
        for fold, p in zip(splits.FOLDS, (0.70, 0.10, 0.20)):
            with self.subTest(fold=fold):
                self.assertLess(abs(counts[splits.FOLDS.index(fold)] - n * p), binomial_tolerance(n, p))

    def test_folds_follow_the_rule_on_the_reference_hash(self):
        rowid = np.random.default_rng(3).integers(1, 12_000_000, size=2_000)
        f = splits.folds(rowid)
        self.assertEqual(f.dtype, np.uint8)
        np.testing.assert_array_equal(f, [reference_fold(reference_unit(int(r), FOLD_KEY)) for r in rowid],
                                      "train below 0.70, validation below 0.80, test otherwise")

    def test_the_same_key_gives_the_same_folds_and_another_key_others(self):
        rowid = np.arange(1, 100_001)
        np.testing.assert_array_equal(splits.folds(rowid), splits.folds(rowid.copy()))
        moved = (splits.folds(rowid) != splits.folds(rowid, key=FOLD_KEY + 1)).mean()
        self.assertGreater(moved, 0.4, "independent assignments disagree on 1 - 0.7^2 - 0.1^2 - 0.2^2 = 46% of games")


class ReservedIds(unittest.TestCase):
    def test_the_reserved_share_is_f(self):
        player_hash = np.random.default_rng(4).integers(0, M64, size=1_000_000, dtype=np.uint64)
        for share in (RESERVE_SHARE, 0.10):
            with self.subTest(share=share):
                reserved = splits.reserved_ids(player_hash, share)
                self.assertLess(abs(int(reserved.sum()) - share * len(player_hash)), binomial_tolerance(len(player_hash), share))

    def test_reserved_ids_follow_the_rule_on_the_reference_hash(self):
        player_hash = np.random.default_rng(5).integers(0, M64, size=2_000, dtype=np.uint64)
        np.testing.assert_array_equal(splits.reserved_ids(player_hash, 0.3),
                                      [reference_unit(int(h), RESERVE_KEY) < 0.3 for h in player_hash])

    def test_reserved_count_equals_a_brute_force_count_in_memory_and_memory_mapped(self):
        rng = np.random.default_rng(6)
        player = np.argsort(rng.random((500, 300)), axis=1)[:, :10].astype(np.uint32)
        reserved = rng.random(300) < 0.3
        expected = [sum(bool(reserved[p]) for p in row) for row in player.tolist()]
        self.assertGreater(len(set(expected)), 3, "the counts vary, so the comparison means something")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            np.save(Path(d) / "player.npy", player)
            mapped = np.load(Path(d) / "player.npy", mmap_mode="r")
            self.assertIsInstance(mapped, np.memmap)
            for name, p in (("in memory", player), ("memory-mapped", mapped)):
                with self.subTest(player=name):
                    k = splits.reserved_count(p, reserved)
                    self.assertEqual(k.dtype, np.uint8)
                    np.testing.assert_array_equal(k, expected)
            del p, mapped


class Subsample(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.rowid = np.cumsum(rng.integers(1, 5, size=2_000))
        self.pool = rng.random(2_000) < 0.5

    def test_the_subsample_is_the_n_pool_games_with_the_smallest_hash(self):
        u = {int(r): reference_unit(int(r), splits.SUBSAMPLE_KEYS[0]) for r in self.rowid[self.pool]}
        for n in (0, 1, 250, int(self.pool.sum())):
            with self.subTest(n=n):
                keep = splits.subsample(self.rowid, self.pool, n)
                self.assertEqual(int(keep.sum()), n)
                self.assertFalse((keep & ~self.pool).any(), "inside the pool")
                self.assertEqual(set(self.rowid[keep].tolist()), set(sorted(u, key=u.get)[:n]))

    def test_subsamples_are_nested_as_n_grows(self):
        for key in splits.SUBSAMPLE_KEYS:
            with self.subTest(key=hex(key)):
                masks = [splits.subsample(self.rowid, self.pool, n, key) for n in (100, 300, 600, int(self.pool.sum()))]
                for small, large in zip(masks, masks[1:]):
                    self.assertFalse((small & ~large).any(), "each subsample lies inside every larger one")

    def test_different_keys_give_different_subsamples(self):
        a, b = (splits.subsample(self.rowid, self.pool, 300, key) for key in splits.SUBSAMPLE_KEYS[:2])
        self.assertLess(int((a & b).sum()), 250, "two independent draws of 300 from about 1,000 share about 90")

    def test_more_games_than_the_pool_raises(self):
        for n in (int(self.pool.sum()) + 1, -1):
            with self.subTest(n=n), self.assertRaises(ValueError):
                splits.subsample(self.rowid, self.pool, n)


def synthetic_games(games: int = 100_000, ids: int = 100_000, seed: int = 0):
    """A Split over games with ten distinct player ids each, drawn with heavy-tailed activity, with
    the player array and the reserved-id flags it was counted from."""
    rng = np.random.default_rng(seed)
    activity = rng.lognormal(0.0, 1.0, ids)
    player = np.sort(rng.choice(ids, size=(games, 10), p=activity / activity.sum()), axis=1)
    repeat = np.zeros(player.shape, dtype=bool)
    repeat[:, 1:] = player[:, 1:] == player[:, :-1]
    player[repeat] = ids + np.arange(repeat.sum())  # a repeated draw becomes a fresh id, so each game has ten distinct ids
    player_hash = np.sort(rng.integers(0, M64, size=ids + int(repeat.sum()), dtype=np.uint64))
    reserved = splits.reserved_ids(player_hash)
    rowid = np.cumsum(rng.integers(1, 4, size=games))
    split = splits.Split(fold=splits.folds(rowid), reserved=splits.reserved_count(player, reserved), rowid=rowid,
                         platform=rng.integers(0, len(CODES["platform"]), size=games).astype(np.uint8),
                         source=rng.integers(0, len(CODES["crawled_from"]), size=games).astype(np.uint8))
    return split, player, reserved


class Designs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split, cls.player, cls.reserved = synthetic_games()
        cls.designs = splits.designs(cls.split, CODES)
        cls.train, cls.validation, cls.test = (cls.split.fold == f for f in (TRAIN, VALIDATION, TEST))
        cls.clean = ~cls.reserved[cls.player].any(axis=1)
        cls.diamond = cls.split.source == CODES["crawled_from"].index("diamond_plus")

    def server(self, name):
        return self.split.platform == CODES["platform"].index(name)

    def test_every_held_out_server_has_both_designs(self):
        self.assertEqual(set(self.designs), {"primary", "leave_players_out", "single_source_primary",
                                             "single_source_leave_players_out",
                                             *(f"{kind}_{s}" for s in HELD_OUT_SERVERS for kind in ("without", "matched"))})

    def test_every_design_keeps_its_sets_disjoint_and_inside_their_folds(self):
        for name, d in self.designs.items():
            with self.subTest(design=name):
                self.assertFalse((d.train & d.validation).any() or (d.train & d.test).any() or (d.validation & d.test).any(),
                                 "train, validation and test are pairwise disjoint")
                self.assertFalse((d.train & ~self.train).any(), "train inside the train fold")
                self.assertFalse((d.validation & ~self.validation).any(), "validation inside the validation fold")
                self.assertFalse((d.test & ~self.test).any(), "test inside the test fold")
                self.assertTrue(d.train.any() and d.validation.any() and d.test.any(), "no set is empty")

    def test_primary_is_the_three_folds(self):
        d = self.designs["primary"]
        for got, fold in ((d.train, self.train), (d.validation, self.validation), (d.test, self.test)):
            np.testing.assert_array_equal(got, fold)

    def test_leave_players_out_never_fits_on_a_reserved_id(self):
        for name, scope in (("leave_players_out", True), ("single_source_leave_players_out", self.diamond)):
            d = self.designs[name]
            with self.subTest(design=name):
                fitted = d.train | d.validation
                self.assertFalse(self.reserved[self.player[fitted]].any(), "no reserved id in any game it fits on")
                self.assertFalse((self.split.reserved[fitted] > 0).any(), "no game with k > 0 where it fits")
                np.testing.assert_array_equal(d.train, self.train & self.clean & scope, "every other train-fold game")
                np.testing.assert_array_equal(d.validation, self.validation & self.clean & scope)
        np.testing.assert_array_equal(self.designs["leave_players_out"].test, self.test, "scored on the whole test fold")

    def test_leave_players_out_trains_on_about_a_share_one_minus_f_to_the_tenth(self):
        f = RESERVE_SHARE
        share = float((self.split.reserved[self.train] == 0).mean())
        games_per_id = np.bincount(self.player[self.train].ravel()).astype(np.float64)
        # Reserving a whole id removes all of its games at once, so the share varies more than binomially.
        sd = np.sqrt(f * (1 - f) ** 19 * (games_per_id ** 2).sum()) / self.train.sum()
        self.assertLess(abs(share - (1 - f) ** 10), 4 * sd,
                        f"clean share of the train fold {share:.4f} against (1 - f)^10 = {(1 - f) ** 10:.4f}, SD {sd:.4f}")
        self.assertEqual(int(self.designs["leave_players_out"].train.sum()), int((self.split.reserved[self.train] == 0).sum()))

    def test_without_a_server_never_fits_on_it_and_scores_its_test_games(self):
        for name in HELD_OUT_SERVERS:
            d, s = self.designs[f"without_{name}"], self.server(name)
            with self.subTest(server=name):
                self.assertFalse((s & (d.train | d.validation)).any(), "no game of the held-out server where it fits")
                np.testing.assert_array_equal(d.train, self.train & ~s, "every other train-fold game")
                np.testing.assert_array_equal(d.validation, self.validation & ~s)
                np.testing.assert_array_equal(d.test, self.test & s, "exactly the server's test games")

    def test_matched_has_the_size_of_without_and_the_same_test_games(self):
        for name in HELD_OUT_SERVERS:
            matched, without = self.designs[f"matched_{name}"], self.designs[f"without_{name}"]
            with self.subTest(server=name):
                self.assertEqual(int(matched.train.sum()), int(without.train.sum()))
                self.assertEqual(int(matched.validation.sum()), int(without.validation.sum()))
                np.testing.assert_array_equal(matched.test, without.test)
                self.assertTrue((matched.train & self.server(name)).any(), "a subsample of the whole train fold, server included")

    def test_single_source_designs_hold_only_diamond_plus_games(self):
        for name in ("single_source_primary", "single_source_leave_players_out"):
            d = self.designs[name]
            with self.subTest(design=name):
                self.assertFalse(((d.train | d.validation | d.test) & ~self.diamond).any())
                np.testing.assert_array_equal(d.test, self.test & self.diamond)
        np.testing.assert_array_equal(self.designs["single_source_primary"].train, self.train & self.diamond)


class Load(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = build_quietly(Path(cls._tmp.name), "arrays")
        cls.mask = selection.mask(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def field(self, name):
        return np.asarray(dataset.load(name, self.root))

    def test_the_split_has_one_row_per_selected_game(self):
        s = splits.load(self.root)
        self.assertEqual(int(self.mask.sum()), 4)
        for name, source in (("rowid", "rowid"), ("platform", "platform"), ("source", "crawled_from")):
            with self.subTest(field=name):
                np.testing.assert_array_equal(getattr(s, name), self.field(source)[self.mask])
        self.assertEqual(len(s.fold), 4)

    def test_folds_are_the_keyed_hash_of_the_rowid(self):
        rowid = self.field("rowid")[self.mask]
        self.assertEqual(splits.load(self.root).fold.tolist(),
                         [reference_fold(reference_unit(int(r), FOLD_KEY)) for r in rowid])

    def test_reserved_counts_equal_a_brute_force_count(self):
        player, player_hash = self.field("player")[self.mask], self.field("player_hash")
        for share in (RESERVE_SHARE, 0.5):
            with self.subTest(share=share):
                flags = [reference_unit(int(h), RESERVE_KEY) < share for h in player_hash]
                expected = [sum(flags[p] for p in row) for row in player.tolist()]
                self.assertEqual(splits.load(self.root, share).reserved.tolist(), expected)
        self.assertGreater(len(set(expected)), 1, "at share 0.5 the counts vary")

    def test_removed_games_are_exactly_the_complement_of_the_selection(self):
        kept, removed = selection.load(self.root), selection.load(self.root, removed=True)
        for name in selection.Games._fields:
            with self.subTest(field=name):
                np.testing.assert_array_equal(getattr(removed, name), self.field(name)[~self.mask])
                self.assertEqual(getattr(removed, name).dtype, getattr(kept, name).dtype)
        self.assertEqual(len(kept.blue_win) + len(removed.blue_win), len(self.mask))
        self.assertEqual(self.field("duration")[~self.mask].tolist(), [899], "only EUW1_200 ends before 15 minutes")


if __name__ == "__main__":
    unittest.main()
