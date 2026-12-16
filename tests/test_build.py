"""The P0 build: every class of input survives the trip from SQLite to arrays, at every chunk
boundary, and every kind of bad or changed data is caught. Runs on synthetic data only."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import scripts.p0.build as build_module
from scripts.p0.build import build
from src import dataset
from src.dataset import FIELDS, puuid_hash
from tests.synthetic import BAN_ONLY, CHAMPS, GAMES, N_PLAYERS, PROGRESS, decode, expected, game, make_db, open_fields, \
    puuid, rows


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def built(self, games=GAMES, name="arrays", **kw):
        db = make_db(self.dir / f"{name}.sqlite", games, **kw)
        return db, self.dir / name, build(db, self.dir / name)

    def quiet(self, fn, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*args)

    def arrays(self, root: Path) -> dict[str, np.ndarray]:
        return {f.stem: np.load(f) for f in sorted(root.glob("*.npy"))}


class RoundTrip(Case):
    def test_every_input_class_decodes_to_its_row(self):
        db, root, _ = self.built()
        fields, codes = open_fields(root), dataset.codes(root)
        for i, row in enumerate(rows(db)):
            with self.subTest(game=row["match_id"]):
                self.assertEqual(decode(fields, codes, i), expected(row))

    def test_bookkeeping_tables_map_to_player_ids(self):
        _, root, _ = self.built()
        player_hash = np.asarray(dataset.load("player_hash", root))
        pid = {p: int(np.searchsorted(player_hash, puuid_hash(puuid(p)))) for p in (0, 1)}
        load = lambda name: dataset.load(name, root, audit=True).tolist()
        self.assertEqual(load("roster_player"), [pid[0], pid[1], -1, pid[0]], "a roster player in no game gets -1")
        self.assertEqual(load("progress_player"), [pid[0], pid[1], -1])
        self.assertEqual(load("progress_crawled_until"), [r[2] if r[2] is not None else -1 for r in PROGRESS])
        self.assertEqual(load("progress_found"), [3, 1, -1], "NULL becomes -1")


class Codes(Case):
    def test_code_tables_are_sorted_by_their_natural_order(self):
        _, root, _ = self.built()
        codes = dataset.codes(root)
        self.assertEqual(codes["patch"], ["16.9", "16.19", "16.20"], "numeric, not text, order")
        self.assertEqual(codes["platform"], ["EUW1", "KR", "NA1"])
        self.assertEqual([c[0] for c in codes["champion"]], sorted([c for c, _ in CHAMPS] + [BAN_ONLY]))
        self.assertIn([BAN_ONLY, None], codes["champion"], "a champion seen only in bans has no name")

    def test_insert_order_changes_row_order_only(self):
        _, a, _ = self.built()
        _, b, _ = self.built(list(reversed(GAMES)), name="reversed")
        self.assertEqual(dataset.codes(a), dataset.codes(b))
        decoded = lambda root: sorted((decode(open_fields(root), dataset.codes(root), i) for i in range(len(GAMES))),
                                      key=lambda g: g["game_creation"])
        strip = lambda games: [{k: v for k, v in g.items() if k != "rowid"} for g in games]
        self.assertEqual(strip(decoded(a)), strip(decoded(b)))


class Boundaries(Case):
    def test_chunk_and_block_sizes_do_not_change_the_output(self):
        _, root, _ = self.built()
        reference = self.arrays(root)
        for chunk, union_every, block in ((1, 1, 1), (2, 1, 3), (4, 2, 2), (5, 20, 1_000_000)):
            with self.subTest(chunk=chunk, block=block), \
                    mock.patch.object(build_module, "CHUNK", chunk), \
                    mock.patch.object(build_module, "UNION_EVERY", union_every), \
                    mock.patch.object(build_module, "BLOCK", block):
                _, other, _ = self.built(name=f"chunk{chunk}")
                for name, arr in self.arrays(other).items():
                    np.testing.assert_array_equal(arr, reference[name], err_msg=name)

    def test_limit_takes_a_prefix(self):
        # Codes are numbered per build, so compare decoded games, never raw codes across builds.
        db = make_db(self.dir / "d.sqlite")
        build(db, self.dir / "full")
        full = open_fields(self.dir / "full"), dataset.codes(self.dir / "full")
        for limit in (1, len(GAMES) - 1, len(GAMES), len(GAMES) + 10):
            with self.subTest(limit=limit):
                root = self.dir / f"limit{limit}"
                m = build(db, root, limit)
                self.assertEqual(m["n_games"], min(limit, len(GAMES)))
                part = open_fields(root), dataset.codes(root)
                for i in range(m["n_games"]):
                    self.assertEqual(decode(*part, i), decode(*full, i))

    def test_ban_list_length_is_checked_on_both_sides_of_five(self):
        for n_bans, flagged in ((4, 1), (5, 0), (6, 1)):
            with self.subTest(n_bans=n_bans):
                g = game("EUW1_1", bans=([-1] * n_bans, [-1] * 5))
                _, _, m = self.built([g], name=f"bans{n_bans}")
                self.assertEqual(m["checks"]["ban_list_not_5"], flagged)

    def test_puuid_length_is_checked_on_both_sides_of_78(self):
        for length, flagged in ((77, 1), (78, 0), (79, 1)):
            with self.subTest(length=length):
                g = game("EUW1_1")
                g["puuids"] = g["puuids"].replace(puuid(0), "x" * length)
                _, _, m = self.built([g], name=f"puuid{length}")
                self.assertEqual(m["checks"]["puuid_not_78_chars"], flagged)


class Integrity(Case):
    def test_clean_data_passes_every_check(self):
        _, _, m = self.built()
        self.assertEqual(m["checks"], dict.fromkeys(m["checks"], 0))
        self.assertEqual(m["skipped_reasons"], {"remake": 1, "roles": 1})

    def test_each_violation_is_counted_once(self):
        bad = {
            "dup_champion_in_game": game("EUW1_1", picks=[0, 0, *range(2, 10)]),
            "dup_player_in_game": game("EUW1_1", players=[5, 5, *range(2, 10)]),
            "banned_and_picked": game("EUW1_1", bans=([CHAMPS[3][0], -1, -1, -1, -1], [-1] * 5)),
            "patch_not_version_prefix": {**game("EUW1_1"), "patch": "16.18"},
        }
        for check, g in bad.items():
            with self.subTest(check=check):
                _, _, m = self.built(GAMES + [g], name=check)
                self.assertEqual({k: v for k, v in m["checks"].items() if v}, {check: 1})

    def test_a_champion_id_with_two_names_is_counted(self):
        g = game("EUW1_1")
        g["blue_top"] = "Aatrox2"
        _, _, m = self.built(GAMES + [g], name="names")
        self.assertEqual(m["checks"]["champion_name_conflicts"], 1)

    def test_a_64_bit_collision_is_detected(self):
        real = build_module.puuid_digest
        colliding = lambda p: real(puuid(4))[:8] + real(p)[8:] if p == puuid(5) else real(p)
        with mock.patch.object(build_module, "puuid_digest", colliding):
            _, _, m = self.built(name="collide")
        self.assertEqual(m["checks"]["hash64_collisions"], 1)

    def test_refuses_a_database_with_unmerged_writes(self):
        db = make_db(self.dir / "d.sqlite")
        Path(str(db) + "-wal").write_bytes(b"x")
        with self.assertRaises(SystemExit):
            build(db, self.dir / "out")

    def test_a_failed_build_leaves_no_output(self):
        broken = game("EUW1_1")
        broken["puuids"] = broken["puuids"].replace(f'"{puuid(9)}"', "").replace(", ]", "]")
        db = make_db(self.dir / "d.sqlite", GAMES + [broken])
        with self.assertRaises(SystemExit):
            build(db, self.dir / "out")
        self.assertFalse((self.dir / "out").exists())

    def test_verify_detects_a_changed_array_or_source(self):
        db, root, _ = self.built()
        verify = lambda root: self.quiet(build_module.verify, root)
        self.assertEqual(verify(root), 0)
        champ = root / "champ.npy"
        data = bytearray(champ.read_bytes())
        data[-1] ^= 1
        champ.write_bytes(bytes(data))
        self.assertEqual(verify(root), 1)
        champ.write_bytes(bytes(data[:-1]) + bytes([data[-1] ^ 1]))
        self.assertEqual(verify(root), 0)
        with open(db, "ab") as f:
            f.write(b"\0")
        self.assertEqual(verify(root), 1)


class Reproducibility(Case):
    def test_a_rebuild_is_byte_identical(self):
        db, _, first = self.built()
        second = build(db, self.dir / "again")
        self.assertEqual({k: v["sha256"] for k, v in first["arrays"].items()},
                         {k: v["sha256"] for k, v in second["arrays"].items()})

    def test_builds_without_git(self):
        # CI containers and copies of the code may have no git; the file hashes still identify the code.
        with mock.patch.object(build_module.subprocess, "run", side_effect=FileNotFoundError):
            _, _, m = self.built(name="nogit")
        self.assertEqual((m["code"]["git_head"], m["code"]["git_dirty"]), (None, False))
        self.assertEqual(set(m["code"]["files"]), set(build_module.CODE_FILES))

    def test_the_player_hash_function_is_pinned(self):
        # Changing the hash would silently renumber every player in every saved result.
        self.assertEqual(puuid_hash(puuid(0)), PINNED_HASH)

    def test_player_ids_are_dense_sorted_and_shared_across_games(self):
        _, root, _ = self.built()
        player = np.asarray(dataset.load("player", root))
        player_hash = np.asarray(dataset.load("player_hash", root))
        self.assertTrue(np.all(player_hash[1:] > player_hash[:-1]), "player_hash is strictly increasing")
        self.assertEqual(sorted(set(player.ravel().tolist())), list(range(N_PLAYERS)))
        self.assertEqual(player[0, 0], player[1, 0], "puuid 0 plays in KR_1 and EUW1_10 under one id")


class Registry(Case):
    def test_files_and_dtypes_match_the_registry(self):
        _, root, m = self.built()
        self.assertEqual(set(m["arrays"]), set(FIELDS))
        for name, info in m["arrays"].items():
            self.assertEqual(info["dtype"], FIELDS[name].dtype, name)

    def test_bookkeeping_needs_an_explicit_flag(self):
        _, root, _ = self.built()
        for name, field in FIELDS.items():
            if field.known == "audit":
                with self.subTest(name=name), self.assertRaises(ValueError):
                    dataset.load(name, root)


PINNED_HASH = 5357516087738461574


if __name__ == "__main__":
    unittest.main()
