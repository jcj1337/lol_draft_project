"""Exports a model artifact as a browser bundle, with the Python engine's answers for the TypeScript parity tests.

    python -m scripts.phase2.export_bundle --version m6stack70-1619-1623-cdc26f8d
        outputs/browser/<version>.bin           the bundle (git-ignored)
        outputs/browser/<version>.parity.json   src/engine/value.py's answers on generated drafts (git-ignored)
        outputs/browser/<version>.record.json   sizes, hashes and the bundle's agreement with the artifact (committed)
    python -m scripts.phase2.export_bundle --fixtures
        packages/draft-engine/test/fixtures/    two small synthetic artifacts, formats 1 and 2, as bundles with their
                                                parity files (committed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from src.engine import artifact, bundle, value
from src.engine.artifact import ROLES

MODELS = Path("outputs/models")
OUT = Path("outputs/browser")
FIXTURES = Path("packages/draft-engine/test/fixtures")
CASES = {"model": 400, "fixture": 66}


class Stream:
    """A 64-bit linear congruential generator, so generated drafts are the same on every platform and numpy version."""

    def __init__(self, seed: int):
        self.state = seed & (2**64 - 1)

    def below(self, n: int) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & (2**64 - 1)
        return (self.state >> 33) % n


def _number(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _draft_case(model: value.PairwiseModel, rng: Stream, i: int) -> dict:
    k, n = i % (value.N_SLOTS + 1), len(model.champions)
    slots = list(range(value.N_SLOTS))
    for j in range(len(slots) - 1, 0, -1):
        r = rng.below(j + 1)
        slots[j], slots[r] = slots[r], slots[j]
    chosen: list[int] = []
    while len(chosen) < k:
        c = rng.below(n)
        if c not in chosen:
            chosen.append(c)
    picks: list[int | None] = [None] * value.N_SLOTS
    for s, c in zip(slots[:k], chosen):
        picks[s] = c
    patch = model.patches[i % len(model.patches)]
    server = None if i % 4 == 3 else model.servers[rng.below(len(model.servers))]
    d = model.draft({s: c for s, c in enumerate(picks) if c is not None}, patch=patch, server=server)
    slot = value.SLOTS[(7 * i) % value.N_SLOTS]
    sup = model.support(d, slot)
    return {
        "picks": picks, "patch": patch, "server": server,
        "log_odds": model.log_odds(d), "probability": model.probability(d),
        "terms": [{"kind": t.kind, "slots": list(t.slots), "champions": list(t.champions), "value": t.value,
                   "games": t.games, "se": t.se} for t in model.terms(d)],
        "slot": slot,
        "candidates": [_number(x) for x in model.candidates(d, slot)],
        "support": {"role_games": sup.role_games.tolist(), "patch_games": sup.patch_games.tolist(),
                    "fewest_pair_games": sup.fewest_pair_games.tolist(), "unseen_pairs": sup.unseen_pairs.tolist(),
                    "se": sup.se.tolist()},
    }


def parity(art: artifact.Artifact, n: int, seed: int) -> dict:
    model, rng = value.PairwiseModel(art), Stream(seed)
    return {"version": model.version, "generated_by": "python -m scripts.phase2.export_bundle", "seed": seed,
            "cases": [_draft_case(model, rng, i) for i in range(n)], "vectors": art.vectors}


def _json(obj) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")


def synthetic(fmt: int, root: Path) -> artifact.Artifact:
    P, K = (3, 14) if fmt == 2 else (2, 12)
    servers = ["S1", "S2", "S3"]
    role_pairs = [{"first": r, "second": r, "enemy": True} for r in ROLES]
    role_pairs += [{"first": a, "second": b, "enemy": e} for e in (True, False)
                   for i, a in enumerate(ROLES) for b in ROLES[i + 1:]]
    G = len(role_pairs)

    def exact_float32s(shape, salt, scale=8192):
        i = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
        return ((((i * i) % 7919 * 2654435761 + salt * 40503) % 2001) - 1000).astype(np.float64) / scale

    def counts(shape, salt):
        i = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
        n = (i * 7919 + salt * 104729) % 53
        return np.where(n % 7 == 0, 0, n * 37).astype(np.uint32)

    pairs = exact_float32s((P, G, K, K) if fmt == 2 else (G, K, K), 3)
    support = counts((G, K, K), 5)
    for g in range(5):
        lane = pairs[..., g, :, :] if fmt == 2 else pairs[g]
        lane[...] = lane - np.swapaxes(lane, -1, -2)
        support[g] = support[g] + support[g].T
    arrays = {"strength": exact_float32s((P, 5, K), 1), "pairs": pairs, "strength_support": counts((P, 5, K), 2), "support": support}
    manifest = {
        "version": f"synthetic-f{fmt}", "model": f"synthetic format-{fmt} artifact for the bundle tests", "kind": "pairwise",
        "champions": [{"code": c, "riot_id": 1000 + c, "key": f"Champ{c}", "name": f"Champ {c}"} for c in range(K)],
        "roles": list(ROLES), "patches": [f"9.{p}" for p in range(P)], "servers": servers, "role_pairs": role_pairs,
        "baseline": {"log_odds_by_server": [0.0125, -0.03125, 0.046875], "unknown_server": 0.009765625},
        "calibration": {"slope": 1.0 if fmt == 2 else 0.875},
        "penalties": {"strength": 12.5, "pair": [100.0 + 37.5 * g for g in range(G)]},
        "dataset": {"synthetic": True}, "training": {"synthetic": True}, "validation": {},
        "limits": "synthetic numbers for tests", "gauge": "none",
    }
    tmp = value.PairwiseModel(artifact.Artifact({**manifest, "format": fmt}, *(arrays[k] for k in
                              ("strength", "pairs", "strength_support", "support")), None, {}))
    picks = np.array([np.roll(np.arange(K), -i)[:10] for i in range(8)])
    patch, server = np.arange(8) % P, np.arange(8) % len(servers)
    vectors = {"picks": picks.tolist(), "patch": patch.tolist(), "server": server.tolist(),
               "log_odds": tmp.log_odds_many(picks, patch, server).tolist(), "note": "synthetic"}
    return artifact.load(artifact.save(root, manifest, arrays, vectors))


def export_model(version: str, n: int) -> dict:
    art = artifact.load(MODELS / version)
    path = bundle.write(art, OUT / f"{version}.bin")
    data = path.read_bytes()
    head, arrays = bundle.decode(data)
    same = all(np.array_equal(arrays[k], getattr(art, k)) for k in bundle.SECTIONS)
    model = value.PairwiseModel(art)
    (OUT / f"{version}.parity.json").write_bytes(_json(parity(art, n, seed=20261225)))
    record = {"version": version, "bundle": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
              "container": head["container"], "source_manifest_sha256": head["source"]["manifest_sha256"],
              "source_format": head["source"]["format"], "header_bytes": int.from_bytes(data[12:16], "little"),
              "sections": head["sections"], "arrays_equal_to_artifact": same,
              "python_self_check_max_abs_probability": value.self_check(model, art.vectors),
              "parity_cases": n, "command": f"python -m scripts.phase2.export_bundle --version {version}"}
    (OUT / f"{version}.record.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def export_fixtures(dest: Path = FIXTURES) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in (1, 2):
            art = synthetic(fmt, Path(tmp))
            name = f"synthetic-f{fmt}"
            written.append(bundle.write(art, dest / f"{name}.bin"))
            out = dest / f"{name}.parity.json"
            out.write_bytes(_json(parity(art, CASES["fixture"], seed=fmt)))
            written.append(out)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", help="an artifact folder under outputs/models")
    ap.add_argument("--fixtures", action="store_true", help="write the synthetic test fixtures")
    ap.add_argument("--cases", type=int, default=CASES["model"])
    args = ap.parse_args()
    if not args.version and not args.fixtures:
        ap.error("give --version, --fixtures or both")
    if args.fixtures:
        for p in export_fixtures():
            print(p, p.stat().st_size)
    if args.version:
        print(json.dumps(export_model(args.version, args.cases), indent=1))


if __name__ == "__main__":
    main()
