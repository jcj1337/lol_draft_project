"""The browser bundle (docs/architecture/08-browser-inference.md): one artifact's scoring tables in a single binary file
that a browser or a Web Worker can fetch once and read as typed-array views without copying.

    offset 0       8 bytes   magic b"LOLDRAFT"
    offset 8       u32       container version (CONTAINER)
    offset 12      u32       header length H in bytes
    offset 16      H bytes   header, UTF-8 JSON
    data start     align(16 + H, 64); each section starts at data start + its offset, a multiple of 64
    last 32 bytes  SHA-256 of every byte before them

Every number is little-endian. The sections are the artifact's strength, pairs, strength_support and support arrays,
byte for byte. The shared part of an M5.2F artifact stays out: the engine shows a pair's whole effect (D-151).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np

from src.engine.artifact import Artifact, ArtifactError

MAGIC = b"LOLDRAFT"
CONTAINER = 1
ALIGN = 64
DIGEST = 32
SECTIONS = ("strength", "pairs", "strength_support", "support")
DTYPES = {"<f4": "f32", "<u4": "u32"}
NUMPY = {v: k for k, v in DTYPES.items()}


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def header(art: Artifact) -> dict:
    m = art.manifest
    return {
        "container": CONTAINER,
        "kind": m.get("kind", "pairwise"),
        "version": m["version"],
        "source": {"format": m["format"], "manifest_sha256": m["manifest_sha256"], "model": m["model"],
                   "status": m.get("status", ""), "created_at": m.get("created_at", "")},
        "champions": [{"code": c["code"], "riot_id": c.get("riot_id"), "key": c["key"], "name": c["name"]} for c in m["champions"]],
        "roles": list(m["roles"]),
        "patches": list(m["patches"]),
        "servers": list(m["servers"]),
        "role_pairs": [{"first": rp["first"], "second": rp["second"], "enemy": bool(rp["enemy"])} for rp in m["role_pairs"]],
        "baseline": {"log_odds_by_server": [float(x) for x in m["baseline"]["log_odds_by_server"]],
                     "unknown_server": float(m["baseline"]["unknown_server"])},
        "slope": float(m["calibration"]["slope"]),
        "penalties": {"strength": float(m["penalties"]["strength"]), "pair": [float(x) for x in m["penalties"]["pair"]]},
        "limits": m.get("limits", ""),
        "gauge": m.get("gauge", ""),
    }


def encode(art: Artifact) -> bytes:
    """The bundle's bytes. Raises ArtifactError for an artifact whose kind or arrays the container cannot hold."""
    head = header(art)
    if head["kind"] != "pairwise":
        raise ArtifactError(f"a bundle holds pairwise models only, not {head['kind']!r}")
    arrays = {"strength": art.strength, "pairs": art.pairs, "strength_support": art.strength_support, "support": art.support}
    sections, blobs, offset = [], [], 0
    for name in SECTIONS:
        a = arrays[name]
        dtype = a.dtype.str
        if dtype not in DTYPES:
            raise ArtifactError(f"{name} has dtype {a.dtype}, which a bundle cannot hold")
        blob = np.ascontiguousarray(a, dtype=dtype).tobytes()
        sections.append({"name": name, "dtype": DTYPES[dtype], "shape": list(a.shape), "offset": offset, "length": len(blob)})
        blobs.append(blob)
        offset = _align(offset + len(blob))
    head["sections"] = sections
    text = json.dumps(head, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    start = _align(16 + len(text))
    out = bytearray(start + offset)
    out[:16] = MAGIC + struct.pack("<II", CONTAINER, len(text))
    out[16:16 + len(text)] = text
    out[16 + len(text):start] = b" " * (start - 16 - len(text))
    for s, blob in zip(sections, blobs):
        out[start + s["offset"]:start + s["offset"] + len(blob)] = blob
    out += hashlib.sha256(out).digest()
    return bytes(out)


def decode(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """The header and the arrays of a bundle, after checking its magic, container version, digest and section bounds."""
    if len(data) < 16 + DIGEST or data[:8] != MAGIC:
        raise ArtifactError("not a model bundle: the magic bytes are missing")
    container, length = struct.unpack("<II", data[8:16])
    if container != CONTAINER:
        raise ArtifactError(f"bundle container {container}; this code reads {CONTAINER}")
    if hashlib.sha256(data[:-DIGEST]).digest() != data[-DIGEST:]:
        raise ArtifactError("the bundle does not match its SHA-256")
    head = json.loads(data[16:16 + length].decode("utf-8"))
    start, end = _align(16 + length), len(data) - DIGEST
    arrays = {}
    for s in head["sections"]:
        lo = start + s["offset"]
        dtype = np.dtype(NUMPY[s["dtype"]])
        if lo % ALIGN or lo + s["length"] > end or s["length"] != dtype.itemsize * int(np.prod(s["shape"])):
            raise ArtifactError(f"section {s['name']} lies outside the bundle or has the wrong length")
        arrays[s["name"]] = np.frombuffer(data, dtype=dtype, count=s["length"] // dtype.itemsize, offset=lo).reshape(s["shape"])
    return head, arrays


def write(art: Artifact, path: Path) -> Path:
    """Writes the bundle to path, atomically. Rewriting the same artifact leaves the file as it was."""
    data, path = encode(art), Path(path)
    if path.exists() and path.read_bytes() == data:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path
