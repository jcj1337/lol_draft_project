"""Q1's selection and record (stage 1.2): the rule's boundary, the field registry, the team swap,
rare-role picks and the selection manifest, on the synthetic build. RealSelection runs only where
data/arrays exists. tests/synthetic.py describes what each fixture game plants."""
import contextlib
import hashlib
import io
import itertools
import json
import math
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.p0.audit import audit
from scripts.p0.build import SLOTS, build
from scripts.q1_2.select import render, select
from src import dataset, selection
from src.dataset import FIELDS
from src.selection import FIELD_USE, INPUTS, ROLES, SIDES, TARGET, TEAM, Games
from tests.synthetic import GAMES, make_db

SELECTED = [row for row in GAMES if row["match_id"] != "EUW1_200"]  # 899 s, the one game under 15 minutes
HASH_CHECK = "arrays whose SHA-256 differs from the P0 manifest"


def build_quietly(d: Path, name: str, games=GAMES) -> Path:
    with contextlib.redirect_stdout(io.StringIO()):
        build(make_db(d / f"{name}.sqlite", games), d / name)
    return d / name


def slot(side: str, role: str) -> int:
    return SIDES.index(side) * TEAM + ROLES.index(role)


def swapped_game(row: dict) -> dict:
    """The same game with the teams exchanged in the collector's schema, so the build encodes it from scratch."""
    half = len(SLOTS) // 2
    out = dict(row)
    for blue, red in zip(SLOTS[:half], SLOTS[half:]):
        for column in ("", "_id"):
            out[blue + column], out[red + column] = row[red + column], row[blue + column]
    out["blue_bans"], out["red_bans"] = row["red_bans"], row["blue_bans"]
    puuids = json.loads(row["puuids"])
    out["puuids"] = json.dumps(puuids[half:] + puuids[:half])
    out["blue_win"] = 1 - row["blue_win"]
    return out


def random_record(n: int = 500, seed: int = 0) -> Games:
    rng = np.random.default_rng(seed)
    return Games(champ=np.argsort(rng.random((n, 170)), axis=1)[:, :2 * TEAM].astype(np.uint8),
                 platform=rng.integers(0, 15, n, dtype=np.uint8), patch=rng.integers(0, 5, n, dtype=np.uint8),
                 blue_win=rng.integers(0, 2, n, dtype=np.int8))


def assert_records_equal(test: unittest.TestCase, actual: Games, expected: Games) -> None:
    for name in Games._fields:
        with test.subTest(field=name):
            a, e = getattr(actual, name), getattr(expected, name)
            test.assertEqual(a.dtype, e.dtype)
            np.testing.assert_array_equal(a, e)


class SyntheticBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.dir = Path(cls._tmp.name)
        cls.root = build_quietly(cls.dir, "arrays")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class Rule(SyntheticBuild):
    def test_the_rule_keeps_900_seconds_and_drops_899(self):
        keep = dict(zip((row["match_id"] for row in GAMES), selection.mask(self.root).tolist()))
        self.assertFalse(keep["EUW1_200"], "899 s is under 15 minutes")
        self.assertTrue(keep["NA1_5"], "900 s is exactly 15 minutes")
        self.assertEqual(sum(keep.values()), len(SELECTED))

    def test_load_returns_the_selected_games_in_rowid_order(self):
        g = selection.load(self.root)
        codes = dataset.codes(self.root)
        decoded = [{"champ": [codes["champion"][c][0] for c in g.champ[i]], "platform": codes["platform"][g.platform[i]],
                    "patch": codes["patch"][g.patch[i]], "blue_win": int(g.blue_win[i])} for i in range(len(g.blue_win))]
        self.assertEqual(decoded, [{"champ": [row[f"{s}_id"] for s in SLOTS], "platform": row["platform"],
                                    "patch": row["patch"], "blue_win": row["blue_win"]} for row in SELECTED])

    def test_the_record_is_in_memory_with_p0_dtypes(self):
        g = selection.load(self.root)
        self.assertEqual([(a.dtype, a.shape) for a in g],
                         [(np.uint8, (4, 10)), (np.uint8, (4,)), (np.uint8, (4,)), (np.int8, (4,))])
        self.assertFalse(any(isinstance(a, np.memmap) for a in g), "a plain array, not a view of the files")


class Fields(unittest.TestCase):
    def test_every_p0_field_has_exactly_one_use(self):
        self.assertEqual(set(FIELD_USE), set(FIELDS), "classify each new P0 field in selection.FIELD_USE")
        self.assertLessEqual(set(FIELD_USE.values()), {"input", "target", "rule", "metadata", "unused"})

    def test_the_inputs_are_exactly_the_approved_three(self):
        self.assertEqual(INPUTS, ("champ", "platform", "patch"),
                         "changing Q1's inputs is a methodological change and needs a decision-log entry (D-030, D-034, D-035)")

    def test_no_input_is_known_after_the_draft(self):
        self.assertEqual({name: FIELDS[name].known for name in INPUTS if FIELDS[name].known != "draft"}, {},
                         "result, collected, identity and audit fields are never Q1 inputs")

    def test_the_target_is_the_result_and_the_record_holds_inputs_then_target(self):
        self.assertEqual(FIELDS[TARGET].known, "result")
        self.assertEqual([name for name, use in FIELD_USE.items() if use == "target"], [TARGET])
        self.assertEqual(Games._fields, INPUTS + (TARGET,))


class TeamSwap(SyntheticBuild):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.swapped = build_quietly(cls.dir, "swapped", [swapped_game(row) for row in GAMES])

    def test_encoding_a_swapped_game_equals_swapping_its_record(self):
        self.assertEqual(dataset.codes(self.swapped), dataset.codes(self.root), "codes are numbered per build")
        assert_records_equal(self, selection.load(self.swapped), selection.swap(selection.load(self.root)))

    def test_swapping_twice_returns_the_original(self):
        for name, g in (("synthetic", selection.load(self.root)), ("random", random_record())):
            with self.subTest(record=name):
                assert_records_equal(self, selection.swap(selection.swap(g)), g)

    def test_each_pick_keeps_its_role_and_changes_side_and_the_outcome_flips(self):
        g = random_record()
        s = selection.swap(g)
        for side, other in (SIDES, SIDES[::-1]):
            for role in ROLES:
                np.testing.assert_array_equal(s.champ[:, slot(other, role)], g.champ[:, slot(side, role)], f"{side} {role}")
        np.testing.assert_array_equal(s.blue_win, 1 - g.blue_win)
        self.assertEqual(s.blue_win.dtype, np.int8)
        np.testing.assert_array_equal(s.platform, g.platform)
        np.testing.assert_array_equal(s.patch, g.patch)

    def test_strength_incidences_change_sign(self):
        def z(champ):
            """z[g, r, c] = 1[blue's r is c] - 1[red's r is c] (Q1.2 §4.4)."""
            out = np.zeros((len(champ), len(ROLES), 256), dtype=np.int8)
            games = np.arange(len(champ))
            for r, role in enumerate(ROLES):
                out[games, r, champ[:, slot("blue", role)]] += 1
                out[games, r, champ[:, slot("red", role)]] -= 1
            return out

        g = random_record()
        self.assertTrue((np.abs(z(g.champ)).sum(axis=(1, 2)) == 2 * TEAM).all(), "ten nonzero incidences per game")
        np.testing.assert_array_equal(z(selection.swap(g).champ), -z(g.champ))

    def test_each_slot_pair_keeps_its_class_and_roles_with_the_teams_exchanged(self):
        labels = Games(champ=np.arange(2 * TEAM, dtype=np.uint8)[None, :], platform=np.zeros(1, np.uint8),
                       patch=np.zeros(1, np.uint8), blue_win=np.zeros(1, np.int8))
        moved_to = {int(c): k for k, c in enumerate(selection.swap(labels).champ[0])}
        side, role = (lambda k: SIDES[k // TEAM]), (lambda k: ROLES[k % TEAM])

        def kind(a, b):
            return "ally" if side(a) == side(b) else "lane" if role(a) == role(b) else "cross-role enemy"

        classes = Counter()
        for a, b in itertools.combinations(range(2 * TEAM), 2):
            a2, b2 = moved_to[a], moved_to[b]
            with self.subTest(pair=(a, b)):
                self.assertEqual(kind(a2, b2), kind(a, b))
                self.assertEqual((role(a2), role(b2)), (role(a), role(b)))
                self.assertTrue(side(a2) != side(a) and side(b2) != side(b), "both picks change team")
            classes[kind(a, b)] += 1
        self.assertEqual(classes, {"lane": 5, "cross-role enemy": 20, "ally": 20})


def games_with(champion: int, picks: list[tuple[str, str]]) -> np.ndarray:
    """One game per (side, role): `champion` in that slot, every other slot a filler fixed to it."""
    champ = np.tile(np.arange(100, 100 + 2 * TEAM, dtype=np.uint8), (len(picks), 1))
    for i, (side, role) in enumerate(picks):
        champ[i, slot(side, role)] = champion
    return champ


class RareRole(unittest.TestCase):
    def test_exactly_one_percent_is_not_rare_and_half_a_percent_is(self):
        for top, rare in ((99, False), (199, True)):
            with self.subTest(top_games=top):
                champ = games_with(7, [("blue", "top")] * top + [("red", "support")])
                flags = selection.rare_role(champ, selection.role_counts(champ))
                expected = np.zeros_like(flags)
                expected[-1, slot("red", "support")] = rare
                np.testing.assert_array_equal(flags, expected, "only the support pick can be rare, and only under 1%")

    def test_shares_count_both_sides(self):
        champ = games_with(7, [("blue", "top")] * 150 + [("red", "top")] * 49 + [("red", "support")])
        counts = selection.role_counts(champ)
        self.assertEqual(counts[ROLES.index("top"), 7], 199)
        self.assertTrue(selection.rare_role(champ, counts)[-1, slot("red", "support")],
                        "1 of 200 picks is rare; red's picks alone would make it 1 of 50")

    def test_role_counts_match_a_direct_count_for_any_block_size(self):
        champ = random_record(n=300).champ
        direct = np.array([[int((champ[:, [slot("blue", role), slot("red", role)]] == c).sum()) for c in range(256)]
                           for role in ROLES])
        for block in (1, 3, 1_000_000):
            with self.subTest(block=block):
                np.testing.assert_array_equal(selection.role_counts(champ, block=block), direct)


class Manifest(SyntheticBuild):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.p0_audit = audit(cls.root)
            cls.r = select(cls.root, cls.p0_audit)

    def hard(self, name, r=None):
        return next(h for h in (r or self.r)["hard"] if h["check"] == name)

    def test_counts_per_patch_and_platform(self):
        c = self.r["counts"]
        self.assertEqual(c["total"]["selected"], 4)
        self.assertEqual({x["patch"]: (x["selected"], x["all"]) for x in c["per_patch"]},
                         {"16.9": (1, 1), "16.19": (2, 3), "16.20": (1, 1)})
        self.assertEqual({x["platform"]: (x["selected"], x["all"]) for x in c["per_platform"]},
                         {"EUW1": (1, 2), "KR": (2, 2), "NA1": (1, 1)})
        self.assertEqual(c["selected_created_before_since"], 1, "NA1_5")

    def test_hard_checks(self):
        self.assertEqual(self.hard(HASH_CHECK)["value"], [])
        self.assertTrue(self.hard("selected games per platform")["ok"], "reconciles with the P0 audit")
        self.assertFalse(self.hard("selected games")["ok"], "4 synthetic games are not the real selection")
        self.assertFalse(self.hard("games per patch")["ok"])

    def test_length_side_and_builds(self):
        games = {x["minute"]: x["games"] for x in self.r["durations"] if x["games"]}
        self.assertEqual(games, {"14": 1, "15": 1, "20+": 3}, "899 s, 900 s and three 1,500 s games")
        self.assertEqual(self.r["side"], {"selected_blue_win_rate": 0.5, "removed_blue_win_rate": 1.0})
        self.assertEqual(self.r["builds"], {"16.9": [["16.9.5.1", 1, 1.0]], "16.19": [["16.19.712.1", 2, 1.0]],
                                            "16.20": [["16.20.1.5", 1, 1.0]]})

    def test_baselines_treat_zero_log_zero_as_zero(self):
        rows = {x["grouping"]: x for x in self.r["baselines"]["rows"]}
        self.assertEqual(rows["none"]["log_loss"], round(math.log(2), 9), "two blue wins in four games")
        self.assertEqual(rows["platform"]["log_loss"], 0.0, "each server's blue side always or never wins")
        self.assertEqual({name: x["k"] for name, x in rows.items()},
                         {"none": 1, "platform": 3, "patch": 3, "platform x patch": 4})

    def test_no_walkthrough_on_a_small_build(self):
        self.assertIsNone(self.r["walkthrough"])

    def test_the_report_renders(self):
        md = render(self.r)
        self.assertIn("## Hard checks", md)
        self.assertIn("| selected games | 4 | 11,450,376 | NO |", md)

    def test_a_changed_array_fails_the_hash_check(self):
        tampered = self.dir / "tampered"
        shutil.copytree(self.root, tampered)
        duration = np.load(self.root / "duration.npy")
        duration[0] += 1
        np.save(tampered / "duration.npy", duration)
        r = select(tampered, self.p0_audit)
        self.assertEqual(self.hard(HASH_CHECK, r)["value"], ["duration"])
        self.assertFalse(self.hard(HASH_CHECK, r)["ok"])


@unittest.skipUnless((dataset.ROOT / "manifest.json").exists(), "needs data/arrays")
class RealSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keep = selection.mask()
        cls.g = selection.load()

    def test_selected_games_per_patch(self):
        self.assertEqual(len(self.g.blue_win), 11_450_376)
        patches = dataset.codes()["patch"]
        self.assertEqual(dict(zip(patches, np.bincount(self.g.patch, minlength=len(patches)).tolist())),
                         {"16.19": 3_258_310, "16.20": 3_308_532, "16.21": 2_712_889, "16.22": 1_871_225, "16.23": 299_420})

    def test_the_committed_manifest_describes_this_selection(self):
        r = json.loads(Path("outputs/q1_2/selection.json").read_text(encoding="utf-8"))
        m = dataset.manifest()
        self.assertEqual(hashlib.sha256(self.keep.astype(np.uint8).tobytes()).hexdigest(), r["mask_sha256"])
        self.assertEqual(r["p0"]["source_sha256"], m["source"]["sha256"])
        self.assertEqual(r["p0"]["arrays"], {name: m["arrays"][name]["sha256"] for name in r["p0"]["arrays"]})

    def test_the_walkthrough_game(self):
        self.assertTrue(self.keep[9481])
        self.assertEqual(int(self.keep[:9481].sum()), 9372, "109 earlier rows ended before 15 minutes")
        self.assertEqual(self.g.champ[9372].tolist(), [118, 100, 155, 130, 137, 80, 150, 115, 47, 36])


if __name__ == "__main__":
    unittest.main()
