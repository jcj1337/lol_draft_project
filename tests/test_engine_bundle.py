from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.phase2 import export_bundle
from src.engine import bundle, value
from src.engine.artifact import ArtifactError

REPO = Path(__file__).resolve().parents[1]


def close(a, b, tol=1e-15) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0, abs_tol=tol)
    return a == b


class Bundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.arts = {fmt: export_bundle.synthetic(fmt, self.root) for fmt in (1, 2)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_keeps_every_number_and_what_scoring_needs(self):
        for fmt, art in self.arts.items():
            head, arrays = bundle.decode(bundle.encode(art))
            for name in bundle.SECTIONS:
                np.testing.assert_array_equal(arrays[name], getattr(art, name))
                self.assertEqual(arrays[name].dtype, getattr(art, name).dtype)
            m = art.manifest
            self.assertEqual(head["slope"], m["calibration"]["slope"])
            self.assertEqual(head["baseline"]["log_odds_by_server"], m["baseline"]["log_odds_by_server"])
            self.assertEqual(head["penalties"]["pair"], m["penalties"]["pair"])
            self.assertEqual([c["name"] for c in head["champions"]], [c["name"] for c in m["champions"]])
            self.assertEqual(head["source"], {"format": fmt, "manifest_sha256": m["manifest_sha256"], "model": m["model"],
                                              "status": "", "created_at": ""})

    def test_sections_start_on_64_byte_boundaries(self):
        for art in self.arts.values():
            data = bundle.encode(art)
            start = bundle._align(16 + int.from_bytes(data[12:16], "little"))
            for s in bundle.decode(data)[0]["sections"]:
                self.assertEqual((start + s["offset"]) % 64, 0)

    def test_the_same_artifact_always_gives_the_same_bytes(self):
        art = self.arts[2]
        self.assertEqual(bundle.encode(art), bundle.encode(art))
        path = bundle.write(art, self.root / "b.bin")
        stamp = path.stat().st_mtime_ns
        bundle.write(art, path)
        self.assertEqual(path.stat().st_mtime_ns, stamp)

    def test_any_changed_byte_is_refused(self):
        data = bundle.encode(self.arts[1])
        for where in (20, len(data) // 2, len(data) - 1):
            broken = bytearray(data)
            broken[where] ^= 1
            with self.assertRaises(ArtifactError):
                bundle.decode(bytes(broken))

    def test_another_container_or_file_is_refused(self):
        data = bytearray(bundle.encode(self.arts[1]))
        with self.assertRaisesRegex(ArtifactError, "magic"):
            bundle.decode(b"NOTMODEL" + bytes(data[8:]))
        data[8] = 2
        with self.assertRaisesRegex(ArtifactError, "container 2"):
            bundle.decode(bytes(data))

    def test_a_model_read_from_the_bundle_scores_like_the_artifact(self):
        art = self.arts[2]
        head, arrays = bundle.decode(bundle.encode(art))
        again = art._replace(**{k: arrays[k] for k in bundle.SECTIONS})
        a, b = value.PairwiseModel(art), value.PairwiseModel(again)
        picks, patch, server = (np.array(art.vectors[k]) for k in ("picks", "patch", "server"))
        np.testing.assert_array_equal(a.log_odds_many(picks, patch, server), b.log_odds_many(picks, patch, server))

    def test_the_committed_typescript_fixtures_are_what_the_exporter_writes(self):
        committed = REPO / export_bundle.FIXTURES
        written = export_bundle.export_fixtures(self.root / "fixtures")
        self.assertEqual(sorted(p.name for p in written), sorted(p.name for p in committed.iterdir()))
        for p in written:
            old = (committed / p.name).read_bytes()
            if p.suffix == ".bin":
                self.assertEqual(p.read_bytes(), old, f"{p.name} changed: rerun python -m scripts.phase2.export_bundle --fixtures")
            else:
                self.assertTrue(close(json.loads(p.read_bytes()), json.loads(old)), f"{p.name} changed")


if __name__ == "__main__":
    unittest.main()
