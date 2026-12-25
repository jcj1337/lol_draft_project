"""The engine's artifact and value model (src/engine/), on a small random artifact whose scores are recomputed here from the
model's definition: a draft's log-odds is the server's baseline plus the slope times signed strengths and pairs."""
from __future__ import annotations

import ast
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.engine import artifact, value
from src.engine.artifact import ROLES, ArtifactError

K, P = 14, 2
NAMES = ["Kog'Maw", "Vex", "Yasuo", "Lulu", *(f"Champ {i}" for i in range(K - 4))]
ROLE_PAIRS = ([{"first": r, "second": r, "enemy": True} for r in ROLES]
              + [{"first": a, "second": b, "enemy": e} for e in (True, False) for a, b in itertools.combinations(ROLES, 2)])


def parts(seed=0, shared=True):
    rng = np.random.default_rng(seed)
    G = len(ROLE_PAIRS)
    lane = np.array([rp["first"] == rp["second"] for rp in ROLE_PAIRS])

    def tables(scale):
        a = rng.normal(0, scale, (G, K, K)).astype(np.float32)
        a[lane] = a[lane] - a[lane].transpose(0, 2, 1)
        return a
    n = rng.integers(0, 5_000, (G, K, K))
    n[lane] = n[lane] + n[lane].transpose(0, 2, 1)
    n[7, 1, 2] = 0
    arrays = {"strength": rng.normal(0, 0.1, (P, 5, K)), "pairs": tables(0.05), "strength_support": rng.integers(0, 9_000, (P, 5, K)), "support": n}
    if shared:
        arrays["shared"] = tables(0.02)
    manifest = {"version": "test-1", "model": "test", "champions": [{"code": i, "riot_id": i, "key": nm.replace("'", "").replace(" ", ""), "name": nm} for i, nm in enumerate(NAMES)],
                "roles": list(ROLES), "patches": ["16.19", "16.20"], "servers": ["EUW1", "KR"], "role_pairs": ROLE_PAIRS,
                "baseline": {"log_odds_by_server": [0.02, -0.01], "unknown_server": 0.01}, "calibration": {"slope": 0.95},
                "penalties": {"strength": 12.5, "pair": [100.0] * G}, "dataset": {}, "training": {}, "validation": {}}
    return manifest, arrays


def by_hand(arrays, picks, patch, base, slope):
    """The definition, slot by slot: a blue pick adds its strength, a red one subtracts it, and every pair of visible picks reads
    the table of its roles, from the blue side for enemies and with the team's sign for allies."""
    S, T = arrays["strength"], np.asarray(arrays["pairs"], dtype=np.float64)
    index = {(rp["first"], rp["second"], rp["enemy"]): g for g, rp in enumerate(ROLE_PAIRS)}
    total = 0.0
    for s, c in enumerate(picks):
        if c is not None:
            total += (1 if s < 5 else -1) * np.float64(np.float32(S[patch, s % 5, c]))
    for i, j in itertools.combinations(range(10), 2):
        if picks[i] is None or picks[j] is None:
            continue
        a, b, enemy = i % 5, j % 5, (i < 5) != (j < 5)
        if enemy and a > b:
            total -= T[index[(ROLES[b], ROLES[a], True)], picks[j], picks[i]]
        else:
            total += (1 if i < 5 else -1) * T[index[(ROLES[a], ROLES[b], enemy)], picks[i], picks[j]]
    return base + slope * total


class Scoring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manifest, self.arrays = parts()
        self.folder = artifact.save(Path(self.tmp.name), self.manifest, self.arrays, {})
        self.model = value.PairwiseModel(artifact.load(self.folder))
        self.rng = np.random.default_rng(1)

    def tearDown(self):
        self.tmp.cleanup()

    def random_draft(self, open_slots=0):
        picks = [int(c) for c in self.rng.permutation(K)[:10]]
        for s in self.rng.permutation(10)[:open_slots]:
            picks[s] = None
        return value.Draft(tuple(picks), int(self.rng.integers(P)), int(self.rng.integers(2)))

    def test_complete_and_partial_drafts_match_the_definition(self):
        for open_slots in (0, 0, 1, 4, 9, 10):
            d = self.random_draft(open_slots)
            want = by_hand(self.arrays, d.picks, d.patch, [0.02, -0.01][d.server], 0.95)
            self.assertAlmostEqual(self.model.log_odds(d), want, places=12)

    def test_the_batch_path_matches_single_drafts(self):
        ds = [self.random_draft() for _ in range(20)]
        z = self.model.log_odds_many(np.array([d.picks for d in ds]), np.array([d.patch for d in ds]), np.array([d.server for d in ds]))
        np.testing.assert_allclose(z, [self.model.log_odds(d) for d in ds], atol=1e-12)

    def test_swapping_the_teams_negates_everything_but_the_baseline(self):
        d = self.random_draft(3)
        s = d._replace(picks=d.picks[5:] + d.picks[:5])
        base = self.model.baseline(d.server)
        self.assertAlmostEqual(self.model.log_odds(d) - base, -(self.model.log_odds(s) - base), places=12)

    def test_a_candidate_s_score_is_the_change_from_leaving_the_slot_open(self):
        for slot in range(10):
            d = self.random_draft(3)
            change = self.model.candidates(d, slot)
            empty = self.model.log_odds(d._replace(picks=tuple(None if s == slot else c for s, c in enumerate(d.picks))))
            taken = {c for s, c in enumerate(d.picks) if s != slot and c is not None}
            for c in range(K):
                if c in taken:
                    self.assertTrue(np.isnan(change[c]))
                    continue
                full = self.model.log_odds(d._replace(picks=tuple(c if s == slot else x for s, x in enumerate(d.picks))))
                self.assertAlmostEqual(empty + change[c], full, places=12)

    def test_terms_add_up_and_carry_the_shared_part(self):
        d = self.random_draft(2)
        terms = self.model.terms(d)
        self.assertAlmostEqual(sum(t.value for t in terms), self.model.log_odds(d), places=12)
        self.assertEqual((len([t for t in terms if t.kind == "strength"]), len([t for t in terms if t.kind == "pair"])), (8, 28))
        self.assertTrue(all(t.shared is not None for t in terms if t.kind == "pair"))
        self.assertTrue(all(t.se > 0 for t in terms if t.kind != "baseline"))

    def test_an_open_draft_on_an_unnamed_server_is_the_average_baseline(self):
        self.assertEqual(self.model.log_odds(value.Draft((None,) * 10, 0)), 0.01)

    def test_names_become_codes_and_bad_input_is_refused(self):
        d = self.model.draft({"blue adc": "kogmaw", "blue support": "Lulu", "red mid": 2}, "16.20", "KR")
        self.assertEqual((d.picks[3], d.picks[4], d.picks[7], d.patch, d.server), (0, 3, 2, 1, 1))
        for picks, patch, server, text in (({"blue mid": "Nobody"}, "16.19", "KR", "unknown champion"), ({"blue middle": "Vex"}, "16.19", "KR", "unknown slot"),
                                           ({"blue mid": "Vex", "red mid": "Vex"}, "16.19", "KR", "twice"), ({"blue mid": "Vex"}, "16.24", "KR", "outside the model"),
                                           ({"blue mid": "Vex"}, "16.19", "XX", "unknown server"), ({"blue mid": 99}, "16.19", "KR", "outside the model")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                self.model.draft(picks, patch, server)

    def test_support_counts_games_and_names_unplayed_pairs(self):
        g = 7
        rp = ROLE_PAIRS[g]
        self.assertEqual((rp["first"], rp["second"], rp["enemy"]), ("top", "adc", True))
        s = self.model.support(value.Draft((1,) + (None,) * 9, 0, 0), "red adc")
        np.testing.assert_array_equal(s.role_games, self.arrays["strength_support"].sum(0)[3])
        self.assertEqual((s.unseen_pairs[2], s.fewest_pair_games[2]), (1, 0))
        want = 0.95 * np.sqrt(1 / (self.arrays["strength_support"][0, 3, 2] / 4 + 12.5) + 1 / 100.0)
        self.assertAlmostEqual(s.se[2], want, places=12)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest, self.arrays = parts()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, manifest=None, arrays=None):
        return artifact.save(self.root, manifest or self.manifest, arrays or self.arrays, {"picks": []})

    def test_round_trip_keeps_every_number_and_the_optional_part(self):
        art = artifact.load(self.save())
        for name in ("strength", "pairs", "shared"):
            np.testing.assert_array_equal(getattr(art, name), np.asarray(self.arrays[name], dtype=np.float32))
        np.testing.assert_array_equal(art.support, self.arrays["support"])
        manifest, arrays = parts(shared=False)
        self.assertIsNone(artifact.load(self.save({**manifest, "version": "test-2"}, arrays)).shared)

    def test_any_changed_byte_is_refused(self):
        folder = self.save()
        for name in ("pairs.f32", "support.u32", "vectors.json"):
            with self.subTest(name):
                data = (folder / name).read_bytes()
                (folder / name).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaisesRegex(ArtifactError, "SHA-256"):
                    artifact.load(folder)
                (folder / name).write_bytes(data)
        m = json.loads((folder / "manifest.json").read_text())
        m["calibration"]["slope"] = 1.2
        (folder / "manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ArtifactError, "changed after"):
            artifact.load(folder)

    def test_a_missing_file_and_an_unknown_format_are_refused(self):
        folder = self.save()
        (folder / "strength.f32").unlink()
        with self.assertRaisesRegex(ArtifactError, "missing"):
            artifact.load(folder)
        with self.assertRaisesRegex(ArtifactError, "manifest"):
            artifact.load(self.root / "nothing")

    def test_broken_numbers_are_refused_on_the_way_in(self):
        bad = {**self.arrays, "pairs": np.where(np.arange(K) == 1, np.nan, self.arrays["pairs"])}
        with self.assertRaisesRegex(ArtifactError, "non-finite"):
            self.save(arrays=bad)
        crooked = self.arrays["pairs"].copy()
        crooked[0, 1, 2] += 1
        with self.assertRaisesRegex(ArtifactError, "antisymmetric"):
            self.save(arrays={**self.arrays, "pairs": crooked})
        self.assertEqual(list(self.root.iterdir()), [], "a refused artifact leaves nothing behind")

    def test_a_version_is_never_overwritten(self):
        folder = self.save()
        self.assertEqual(self.save(), folder, "the same content again is the same version")
        other = {**self.arrays, "strength": self.arrays["strength"] + 1}
        with self.assertRaisesRegex(ArtifactError, "never overwritten"):
            self.save(arrays=other)

    def test_the_index_names_loadable_versions_only(self):
        self.save()
        artifact.write_index(self.root, "test-1", "test-1")
        self.assertEqual(artifact.load_selected(self.root).manifest["version"], "test-1")
        with self.assertRaises(ArtifactError):
            artifact.write_index(self.root, "gone", "test-1")


def per_patch(arrays, seed=5):
    """Format-2 arrays: the format-1 pair tables plus a different antisymmetric-lane offset on each patch."""
    rng = np.random.default_rng(seed)
    lane = np.array([rp["first"] == rp["second"] for rp in ROLE_PAIRS])
    extra = rng.normal(0, 0.05, (P, len(ROLE_PAIRS), K, K)).astype(np.float32)
    extra[:, lane] = extra[:, lane] - extra[:, lane].swapaxes(-1, -2)
    return {**{k: v for k, v in arrays.items() if k != "shared"}, "pairs": arrays["pairs"][None] + extra}


class PatchAxis(unittest.TestCase):
    """Format 2 (docs/research/Q1.4_M6.md §C4): pair tables with a leading patch axis, read at the draft's patch."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest, self.flat = parts(shared=False)
        self.arrays = per_patch(self.flat)
        self.rng = np.random.default_rng(3)

    def tearDown(self):
        self.tmp.cleanup()

    def draft(self, open_slots=0):
        picks = [int(c) for c in self.rng.permutation(K)[:10]]
        for s in self.rng.permutation(10)[:open_slots]:
            picks[s] = None
        return value.Draft(tuple(picks), int(self.rng.integers(P)), int(self.rng.integers(2)))

    def test_each_patch_reads_its_own_pair_tables(self):
        folder = artifact.save(self.root, self.manifest, self.arrays, {})
        self.assertEqual(artifact.load(folder).manifest["format"], 2)
        model = value.PairwiseModel(artifact.load(folder))
        for open_slots in (0, 4):
            for _ in range(30):
                d = self.draft(open_slots)
                at_patch = {**self.arrays, "pairs": self.arrays["pairs"][d.patch]}
                self.assertAlmostEqual(model.log_odds(d), by_hand(at_patch, d.picks, d.patch, model.baseline(d.server), 0.95), places=9)
                self.assertAlmostEqual(sum(x.value for x in model.terms(d)), model.log_odds(d), places=9)
        d = self.draft()
        other = d._replace(patch=1 - d.patch)
        self.assertNotAlmostEqual(model.log_odds(d) - model.log_odds(other), 0.0, places=6)
        picks = np.array([self.draft().picks for _ in range(50)])
        patch, server = self.rng.integers(0, P, 50), self.rng.integers(0, 2, 50)
        batch = model.log_odds_many(picks, patch, server)
        for i in range(50):
            self.assertAlmostEqual(batch[i], model.log_odds(value.Draft(tuple(int(c) for c in picks[i]), int(patch[i]), int(server[i]))), places=9)

    def test_format_1_is_still_written_and_scores_as_the_same_table_on_every_patch(self):
        flat = artifact.load(artifact.save(self.root, self.manifest, self.flat, {}))
        self.assertEqual(flat.manifest["format"], 1)
        self.assertEqual(flat.pairs.shape, (len(ROLE_PAIRS), K, K))
        repeated = {**self.flat, "pairs": np.repeat(self.flat["pairs"][None], P, 0)}
        tiled = artifact.load(artifact.save(self.root, {**self.manifest, "version": "test-tiled"}, repeated, {}))
        a, b = value.PairwiseModel(flat), value.PairwiseModel(tiled)
        for _ in range(20):
            d = self.draft(open_slots=3)
            self.assertEqual(a.log_odds(d), b.log_odds(d))
            np.testing.assert_array_equal(a.candidates(d, 7), b.candidates(d, 7))
            self.assertEqual(a.terms(d), b.terms(d))

    def test_a_lane_that_is_not_antisymmetric_on_one_patch_is_refused(self):
        crooked = self.arrays["pairs"].copy()
        crooked[1, 0, 1, 2] += 1
        with self.assertRaisesRegex(ArtifactError, "antisymmetric"):
            artifact.save(self.root, self.manifest, {**self.arrays, "pairs": crooked}, {})

    def test_a_format_2_manifest_with_flat_pairs_is_refused(self):
        folder = artifact.save(self.root, self.manifest, self.flat, {})
        m = json.loads((folder / "manifest.json").read_text())
        m["format"] = 2
        m["manifest_sha256"] = artifact.manifest_sha(m)
        (folder / "manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ArtifactError, "shape"):
            artifact.load(folder)


class Independence(unittest.TestCase):
    def test_the_engine_imports_numpy_the_standard_library_and_itself(self):
        folder = Path(value.__file__).parent
        outside = set()
        for f in folder.glob("*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
                outside |= {n for n in names if n.split(".")[0] in ("src", "scripts", "legacy", "torch", "scipy") and not n.startswith("src.engine")}
        self.assertEqual(outside, set(), "the engine must not depend on the training code")


if __name__ == "__main__":
    unittest.main()
