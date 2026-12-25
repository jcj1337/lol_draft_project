"""M6-P's networks as per-patch pair tables (docs/research/Q1.4_M6.md, checkpoint B), the export stage of scripts/q1_4/m6b.py.

A pairs network's token for a slot depends only on (patch, role, champion), so its layer-normed vector x(t, r, c) is a table, and

    f = sum over blue slots of w . x - sum over red slots + sum over slot pairs {i, j} of sign_i g_ij(i, j) + sign_j g_ji(j, i)

with g_rel(a, b) = sum_k (A x_a)_k rho[rel, k] (C x_b)_k. That is a strength table S (patches, 5, K) and, in the role-pair
groups of src.logistic.GROUPS with the signs of src.engine.value._pair_terms, a pair table T (patches, 25, K, K). The patch axis
of T is what keeps the network's patch-specific effects; format-1 artifacts lack it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.q1_3.splits import check
from scripts.q1_4.m6b import slug
from src import transformer
from src.engine import artifact, value
from src.evaluation import sigmoid
from src.logistic import GROUPS

PAIR_TERMS = value._pair_terms([{"first": artifact.ROLES[a], "second": artifact.ROLES[b], "enemy": e} for a, b, e in GROUPS])
PARITY_DRAFTS, PARITY_LIMIT, ANTISYMMETRY_LIMIT, SIZE_LIMIT = 10_000, 1e-6, 1e-9, 20_000_000
STATUS = "candidate for review; not selected (outputs/models/index.json is unchanged)"


def tables(spec: transformer.Spec, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Float64 S (patches, 5, K) and T (patches, 25, K, K) whose sum over a complete draft equals transformer.forward."""
    if spec.mixer != "pairs":
        raise ValueError(f"only a pairs network is a sum of pair tables; got mixer {spec.mixer!r}")
    p = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
    R, K, P, d = transformer.ROLES, spec.champions, spec.patches, spec.dim
    x = (p["champion"][None, None] + p["role"][None, :, None] + p["role_champion"].reshape(R, K, d)[None]
         + p["patch_champion"].reshape(P, K, d)[:, None])
    x = transformer._norm(x, p["norm"], p["shift"])
    left, right = x @ p["left"], x @ p["right"]

    def g(rel: int, a: int, b: int) -> np.ndarray:
        return (left[:, a] * p["rho"][rel]) @ right[:, b].swapaxes(-1, -2)
    T = np.empty((P, len(GROUPS), K, K))
    for k, (a, b, enemy) in enumerate(GROUPS):
        rel = R * R if enemy else 0
        ahead, back = g(rel + R * a + b, a, b), g(rel + R * b + a, b, a).swapaxes(-1, -2)
        T[:, k] = ahead - back if enemy else ahead + back
    return x @ p["readout"], T


def score(S: np.ndarray, T: np.ndarray, champ: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """(n,) draft effect in log-odds of complete drafts, champion codes champ (n, 10) and patch codes patch (n,)."""
    c, t = np.asarray(champ, dtype=np.intp), np.asarray(patch, dtype=np.intp)
    total = np.zeros(len(c))
    for s in range(value.N_SLOTS):
        total += (1.0 if s < transformer.ROLES else -1.0) * S[t, s % transformer.ROLES, c[:, s]]
    for i, j, g, sign in PAIR_TERMS:
        total += sign * T[t, g, c[:, i], c[:, j]]
    return total


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage_export(out: Path, data, args) -> dict:
    finals = json.loads((out / "networks.json").read_text(encoding="utf-8"))["families"]["P"]["finals"]
    selected = artifact.load_selected().manifest
    va = data.validation
    n = min(PARITY_DRAFTS, len(va.y))
    champ, patch = va.champ[:n], va.patch[:n]
    alpha = np.asarray(selected["baseline"]["log_odds_by_server"])[va.platform[:n]]
    fits, hard, kept = {}, [], {}
    for names in finals.values():
        for name in names:
            record = json.loads((out / "fits" / f"{slug(name)}.json").read_text(encoding="utf-8"))
            spec = transformer.Spec(**record["spec"])
            params = {k: v.astype(np.float64) for k, v in np.load(out / "fits" / f"{slug(name)}.npz").items()}
            S, T = tables(spec, params)
            S32, T32 = S.astype("<f4"), T.astype("<f4")
            z_tables = score(S32.astype(np.float64), T32.astype(np.float64), champ, patch)
            z_network = transformer.forward(spec, params, champ, patch)
            swapped = np.concatenate([champ[:, 5:], champ[:, :5]], 1)
            fits[name] = {"parity_max_probability": float(np.abs(sigmoid(alpha + z_tables) - sigmoid(alpha + z_network)).max()),
                          "parity_max_log_odds": float(np.abs(z_tables - z_network).max()),
                          "antisymmetry_max": float(np.abs(score(S, T, swapped, patch) + score(S, T, champ, patch)).max()),
                          "bytes": S32.nbytes + T32.nbytes, "drafts": n}
            f = fits[name]
            hard += [check(f"{name}: tables match the network's probability on {n:,} validation drafts", f["parity_max_probability"],
                           f"<= {PARITY_LIMIT:g}", ok=f["parity_max_probability"] <= PARITY_LIMIT),
                     check(f"{name}: swapping the teams negates the tables' effect", f["antisymmetry_max"], f"<= {ANTISYMMETRY_LIMIT:g}",
                           ok=f["antisymmetry_max"] <= ANTISYMMETRY_LIMIT),
                     check(f"{name}: float32 strength and pair tables fit the size limit", f["bytes"], f"<= {SIZE_LIMIT:,} bytes",
                           ok=f["bytes"] <= SIZE_LIMIT)]
            if not kept:
                kept = {"name": name, "record": record, "strength": S32, "pairs": T32}
    blobs = {"strength.f32": kept["strength"].tobytes(), "pairs.f32": kept["pairs"].tobytes()}
    version = f"m6p-1619-1623-{_sha(blobs['strength.f32'] + blobs['pairs.f32'])[:8]}"
    folder = out / "export" / version
    folder.mkdir(parents=True, exist_ok=True)
    for file, blob in blobs.items():
        (folder / file).write_bytes(blob)
    manifest = {"format": "2-candidate",
                "format_note": "pairs.f32 carries a leading patch axis, (patches, role pairs, K, K), that format 1 lacks, so src/engine "
                               "cannot load this folder yet. Row and column follow format 1 within each patch.",
                "version": version, **{k: selected[k] for k in ("champions", "roles", "patches", "servers", "role_pairs", "baseline")},
                "source_fit": kept["name"], "spec": kept["record"]["spec"], "schedule": kept["record"]["schedule"],
                "files": {file: {"sha256": _sha(blobs[file]), "shape": list(kept[file.split(".")[0]].shape)} for file in blobs},
                "parity": fits[kept["name"]], "status": STATUS}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    exported = {"version": version, "folder": str(folder), "source_fit": kept["name"], "bytes": sum(len(b) for b in blobs.values()), "status": STATUS}
    return {"fits": fits, "exported": exported, "hard": hard}
