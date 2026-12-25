"""Versioned model artifacts (docs/ENGINE_ARCHITECTURE.md §3): one folder per version, holding the numbers, their
provenance and their checks, and no code.

    strength.f32          (patches, 5 roles, K champions) log-odds of each champion against its role's average pick
    pairs.f32             (G role pairs, K, K) log-odds of each pair beyond its two strengths; equal to shared + specific.
                          Format 2 gives it, and shared.f32, a leading patch axis: (patches, G, K, K)
    strength_support.u32  training games behind each strength; divided by its role's total it is the pick frequency
    support.u32           training games behind each pair cell
    shared.f32            the part of pairs a hybrid model assigns to shared structure; absent for other models
    vectors.json          drafts with the log-odds the training code gave them, so any reader can check itself
    manifest.json         version, code tables, baseline, calibration, penalties, provenance, metrics and file hashes

Format 1 has one pair table per role pair for every patch; format 2 (docs/research/Q1.4_M6.md §C4) has one per patch, and
differs in nothing else. save() writes format 1 whenever the pairs have no patch axis, so a format-1 artifact is unchanged.
Arrays are little-endian, row-major, and in the pick-weighted gauge. For role pair g = (first, second, enemy), row x is
the champion in role `first` and column y the champion in role `second`. A lane (first == second) is stored as the full
antisymmetric matrix with the row champion on the team whose log-odds it raises. load() refuses a folder whose format,
shapes, hashes or structure are wrong.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np

FORMATS = (1, 2)
ROLES = ("top", "jungle", "mid", "adc", "support")
FILES = {"strength": ("strength.f32", "<f4"), "pairs": ("pairs.f32", "<f4"), "strength_support": ("strength_support.u32", "<u4"),
         "support": ("support.u32", "<u4"), "shared": ("shared.f32", "<f4")}
OPTIONAL = ("shared",)
REQUIRED = ("version", "model", "champions", "roles", "patches", "servers", "role_pairs", "baseline", "calibration", "penalties",
            "dataset", "training", "validation")


class ArtifactError(ValueError):
    """The folder is not a usable artifact."""


class Artifact(NamedTuple):
    manifest: dict
    strength: np.ndarray
    pairs: np.ndarray
    strength_support: np.ndarray
    support: np.ndarray
    shared: np.ndarray | None
    vectors: dict


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_sha(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return _sha(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode())


def _expected_shapes(manifest: dict) -> dict:
    P, K, G = len(manifest["patches"]), len(manifest["champions"]), len(manifest["role_pairs"])
    pairs = (P, G, K, K) if manifest["format"] == 2 else (G, K, K)
    return {"strength": (P, len(ROLES), K), "strength_support": (P, len(ROLES), K), "pairs": pairs, "support": (G, K, K), "shared": pairs}


def _check_values(manifest: dict, arrays: dict) -> None:
    for name in ("strength", "pairs", "shared"):
        a = arrays.get(name)
        if a is not None and not np.isfinite(a).all():
            raise ArtifactError(f"{name} holds a non-finite value")
    for g, rp in enumerate(manifest["role_pairs"]):
        if rp["first"] == rp["second"]:
            for name in ("pairs", "shared"):
                a = arrays.get(name)
                lane = None if a is None else a[g] if a.ndim == 3 else a[:, g]
                if lane is not None and not np.array_equal(lane, -lane.swapaxes(-1, -2)):
                    raise ArtifactError(f"{name}: lane table {g} is not antisymmetric")
            if not np.array_equal(arrays["support"][g], arrays["support"][g].T):
                raise ArtifactError(f"support: lane table {g} is not symmetric")
    slope = manifest["calibration"]["slope"]
    if not (np.isfinite(slope) and slope > 0):
        raise ArtifactError(f"the calibration slope {slope} is not a positive number")
    if len(manifest["baseline"]["log_odds_by_server"]) != len(manifest["servers"]):
        raise ArtifactError("the baseline does not have one value per server")


def save(root: Path, manifest: dict, arrays: dict, vectors: dict) -> Path:
    """Writes root/<version> and returns it. The folder appears complete or not at all, and an existing version is never
    overwritten: saving identical content again returns it, different content raises."""
    missing = [k for k in REQUIRED if k not in manifest]
    if missing:
        raise ArtifactError(f"the manifest has no {missing}")
    if tuple(manifest["roles"]) != ROLES:
        raise ArtifactError(f"roles must be {ROLES}")
    manifest = {**manifest, "format": 2 if np.ndim(arrays.get("pairs")) == 4 else 1, "files": {}}
    shapes = _expected_shapes(manifest)
    payload = {}
    typed = {}
    for name, (file, dtype) in FILES.items():
        if arrays.get(name) is None:
            if name in OPTIONAL:
                continue
            raise ArtifactError(f"array {name!r} is missing")
        a = np.ascontiguousarray(arrays[name], dtype=dtype)
        if a.shape != shapes[name]:
            raise ArtifactError(f"{name} has shape {a.shape}, expected {shapes[name]}")
        typed[name] = a
        payload[file] = a.tobytes()
        manifest["files"][name] = {"path": file, "dtype": dtype, "shape": list(a.shape), "sha256": _sha(payload[file])}
    _check_values(manifest, typed)
    payload["vectors.json"] = json.dumps(vectors, allow_nan=False).encode()
    manifest["files"]["vectors"] = {"path": "vectors.json", "sha256": _sha(payload["vectors.json"])}
    manifest = json.loads(json.dumps(manifest, allow_nan=False))
    manifest["manifest_sha256"] = manifest_sha(manifest)
    folder = Path(root) / manifest["version"]
    if folder.exists():
        old = load(folder).manifest["files"]
        if old == manifest["files"]:
            return folder
        raise ArtifactError(f"{folder} exists with other content; a version is never overwritten")
    tmp = folder.with_name(folder.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for file, data in payload.items():
        (tmp / file).write_bytes(data)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(tmp, folder)
    return folder


def load(folder: Path) -> Artifact:
    """The artifact in folder, after checking its format, manifest hash, every file's hash and shape, and its structure."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ArtifactError(f"{folder} has no readable manifest.json: {e}") from e
    if manifest.get("format") not in FORMATS:
        raise ArtifactError(f"{folder} has format {manifest.get('format')!r}; this code reads {FORMATS}")
    if manifest.get("manifest_sha256") != manifest_sha(manifest):
        raise ArtifactError(f"{folder}: manifest.json was changed after it was written")
    shapes = _expected_shapes(manifest)
    arrays: dict = {}
    raw = {}
    for name, entry in manifest["files"].items():
        try:
            data = (folder / entry["path"]).read_bytes()
        except OSError as e:
            raise ArtifactError(f"{folder}: {entry['path']} is missing") from e
        if _sha(data) != entry["sha256"]:
            raise ArtifactError(f"{folder}: {entry['path']} does not match its SHA-256")
        if name == "vectors":
            raw = json.loads(data)
            continue
        if tuple(entry["shape"]) != shapes[name]:
            raise ArtifactError(f"{folder}: {name} has shape {entry['shape']}, expected {shapes[name]}")
        arrays[name] = np.frombuffer(data, dtype=entry["dtype"]).reshape(entry["shape"])
    missing = [n for n in FILES if n not in arrays and n not in OPTIONAL]
    if missing:
        raise ArtifactError(f"{folder}: the manifest lists no {missing}")
    _check_values(manifest, arrays)
    return Artifact(manifest, arrays["strength"], arrays["pairs"], arrays["strength_support"], arrays["support"], arrays.get("shared"), raw)


def size_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in Path(folder).iterdir())


def write_index(root: Path, selected: str, fallback: str) -> Path:
    """root/index.json, which names the version the engine loads and the one it falls back to."""
    for v in (selected, fallback):
        load(Path(root) / v)
    path = Path(root) / "index.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"selected": selected, "fallback": fallback}, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_selected(root: Path = Path("outputs/models"), which: str = "selected") -> Artifact:
    index = json.loads((Path(root) / "index.json").read_text(encoding="utf-8"))
    return load(Path(root) / index[which])
