"""Checkpoint C of M5: fits of M5.1, M5.2 and M5.2F, their equivalence checks, the optimizer benchmark and
one full-scale fit (docs/research/Q1.4_M5.md §4, §5, §7.7, §9.6 and §9.7).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5 [--stages equivalence,bench,full_fit] [--device cpu|cuda] [--full-fit-device cpu|cuda]
                              [--allow-cpu-fallback] [--threads 6] [--games 1000000] [--root data/arrays]
                              [--out outputs/q1_4] [--name m5] [--smoke]
    python -m scripts.q1_4.m5 --report [--out outputs/q1_4] [--name m5] [--smoke]

A configuration names a family and exponents of 2: M51 (lowrank, k, kappa_F = 2**eF, kappa_S = 2**eS), M52
(convex H-C, kappa_R = 2**eR, kappa_tau = 2**eT) and M52F (factorized H-F at M5.1's k and kappa_F, with
kappa_R). Penalties come from the training games of the setup a fit runs on: strengths 2**eS times LR3's
empirical-Bayes strength penalty, factors gamma_g = kappa_F sqrt(lambda_g^EB) (lanes sqrt(2 lambda_g^EB)),
residuals mu_g = kappa_R mu_g^EB, and H-C's threshold tau_g = kappa_tau (sqrt(K_a) + sqrt(K_b)) / sqrt(mu_g)
with gamma = tau mu. Until checkpoint D supplies the cross-fitted mu^EB (residual_eb), mu^EB is lambda^EB.

Every fit runs preconditioned L-BFGS (scripts/q1_4/logistic.lbfgs) on src/lowrank.objective, records where
its start came from and on which games, and refuses a start fitted on other games (§7.7 rule 1). With a
store and checkpoint_every, a fit saves phi every checkpoint_every iterations and resumes from the last
save with an empty L-BFGS memory, then runs the restart check (§9.7).

A stored result is reused only when its provenance matches. Every fit and every benchmark run goes to
outputs/q1_4/m5/c2/fits/ (smoke: outputs/q1_4/m5_smoke/c2/...) through tune.Store with a fingerprint: the
dataset manifests, the SHA-256 of the training rowids, the spec, the start, the stopping rule, the device
its passes ran on, the thread count, the SHA-256 of FILES and the library versions. A finished result is
reused, and a mid-fit checkpoint resumed, only under an equal fingerprint; otherwise the log names the
fields that differ and the result is recomputed. Stages are always recomputed from these units, so a rerun
after a stop repeats only the unit in progress. A run writes .../c2/<name>.json and .../c2/stages/<name>/
<stage>.json (--name, default m5); the stage files are records and are never read back. A run under another
name, such as the GPU measurements, shares the stored units without overwriting another run's record.

--device cuda needs a CUDA build of torch and a CUDA device. Without one the run stops before it reads any
data, unless --allow-cpu-fallback is given; then every GPU part runs on the CPU or is skipped, and the
records say which device ran. --full-fit-device (default: --device) sets the device of the full fit.

--smoke checks the code paths on at most SMOKE_GAMES training games: every stage, the full fit included,
runs on the nested subsample of that size with an LR3 fitted on it. The full training fold is read only
for the load's hard checks and counts, and no fit runs on it.

    equivalence  On the --games subsample: LR3 at the selected penalties, H-C (M52, eR 0, eT -2) from it, and
                 H-F at k = 32 with H-C's gamma and mu from LR3's spectral start; their agreement, both
                 certificates, H-C's limit at tau above every singular value, and CPU against GPU passes.
    bench        The same subsample and LR3. M51 (k 8) and M52 by L-BFGS from the spectral start, M51 from
                 three random starts, and Adam at three rates; q14.select's rule on the time to the target,
                 over both models and for each model.
    full_fit     M51 (k 8) on the whole training fold from the selected full-fold LR3's spectral start, with
                 mid-fit checkpoints, the restart check and a projection of checkpoint D's cost. LR3's fit
                 record predates the games hash, so its provenance is verified by recomputation: its
                 objective, gradient norm and validation loss on this setup's games must equal the record.
                 As in scripts/q1_4/svd.py, a smoke run records the restart check without making it a hard
                 check.

No test-fold outcome is read (scripts.q1_4.logistic.load).

Checkpoint C2.1 (Q1.4_M5, C21.2 to C21.6). A real run belongs to an execution plan: --plan and --experiment name
its entry, its arguments must equal the entry's, and scripts.q1_4.m5_guard's gate lets it start only when every
experiment it requires is completed under the current code and data; the outcome goes to the plan's ledger.
Only --smoke runs need no plan. A watchdog (m5_guard.CPU_POLICY or GPU_POLICY) is polled at every L-BFGS iteration,
restart check and certificate group: the pause file, Ctrl+C or a resource breach saves the fit's checkpoint and
exits 4, and the same command resumes. Exit codes: 0 completed, 1 a hard check failed, 2 usage, 3 blocked by a
gate, 4 interrupted, 5 crashed, 6 too little free memory. The certificate checks are D-119's (certificate_checks)
and the CPU/GPU gradient check is D-120's (gpu_checks); a GPU run records D-121's memory checks instead of the
1,500 MB rule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.p0.audit import table
from scripts.p0.build import REPO, peak_memory_mb, sha256
from scripts.q1_3 import counting
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_guard, m5_torch, pooled, report, tune
from scripts.q1_4 import spectral as sp
from src import dataset, logistic, lowrank, splits
from src.evaluation import logit, sigmoid
from src.logistic import GROUP_BLOCK, GROUPS
from src.splits import SUBSAMPLE_KEYS

FAMILIES = {"M51": "lowrank", "M52": "convex", "M52F": "factorized"}
KS = (1, 2, 4, 8, 16, 32)
TAU_GRID = {"full": (-1, -2, -3, -4), "pilot": (0, -1, -2, -3)}
RANDOM_SEEDS = (1, 2, 3)
RANDOM_SCALE = 1e-2
CHECKPOINT_EVERY = 100
EXPONENT_RANGE = 8
KEY_FIELDS = {"M51": ("k", "F", "S"), "M52": ("R", "T", "S"), "M52F": ("k", "F", "R", "S")}
FIELD = {"k": "k", "F": "eF", "S": "eS", "R": "eR", "T": "eT"}

FILES = ("scripts/q1_4/m5.py", "scripts/q1_4/m5_torch.py", "src/lowrank.py", "src/logistic.py", "scripts/q1_4/spectral.py",
         "scripts/q1_4/tune.py", "scripts/q1_4/logistic.py", "scripts/q1_4/pooled.py", "scripts/q1_3/counting.py")
WATCHDOG: m5_guard.Watchdog | None = None
STAGES = ("equivalence", "bench", "full_fit")
SELECTED = {"S": 0, "L": -1, "X": -1, "A": -1}
BLOCK_CLASS = {"lane": "L", "cross_role": "X", "ally": "A"}
FULL_GAMES, SMOKE_GAMES = 1_000_000, 3_000
EQUIVALENCE_K = 32
EQUIVALENCE_GAP, CERTIFICATE_TOLERANCE, LIMIT_TOLERANCE = 1e-8, 1e-6, 1e-12
STATIONARITY_RELATIVE = 1e-12
GPU_F_TOLERANCE, GPU_RELATIVE, GPU_ABSOLUTE = 1e-12, 1e-10, 1e-14
GPU_NORM_RELATIVE = 1e-12
ADAM_RATES = (1e-3, 3e-3, 1e-2)
ADAM_EPOCHS, ADAM_BATCH, ADAM_DECAY = 30, 8192, 10
SMOKE_ADAM_EPOCHS = 2
D_FITS, D_SCENARIOS = 44, (250, 600, 1_700)
TIGHT_PASSES = q14.TIGHT_PASSES
LR3_F_TOLERANCE, LR3_GRADIENT_TOLERANCE, LR3_VALIDATION_TOLERANCE = 1e-12, 1e-9, 1e-12


class Config(NamedTuple):
    """A family and its exponents of 2; k is the rank for M51 and M52F, 0 for M52."""
    family: str
    k: int = 0
    eF: int = 0
    eS: int = 0
    eR: int = 0
    eT: int = 0


def _half_step(v) -> bool:
    return isinstance(v, float) and v * 2 == int(v * 2) and v != int(v)


def check_config(cfg: Config, scale: str = "full", beyond_grid: bool = False) -> Config:
    """cfg if it is a legal configuration at this scale ("full" or "pilot"), else ValueError. beyond_grid lets M52's eT
    leave TAU_GRID by D-069's edge rule or the half step of the factor-2 refinement (D-094, D-132): any multiple of 1/2
    within EXPONENT_RANGE."""
    if scale not in TAU_GRID:
        raise ValueError(f"unknown scale {scale!r}; expected one of {sorted(TAU_GRID)}")
    if cfg.family not in FAMILIES:
        raise ValueError(f"unknown family {cfg.family!r}; expected one of {sorted(FAMILIES)}")
    for name in ("k", "eF", "eS", "eR", "eT"):
        v = getattr(cfg, name)
        if name == "eT" and beyond_grid and _half_step(v):
            continue
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an int, got {v!r}")
    for name in ("eF", "eS", "eR", "eT"):
        if abs(getattr(cfg, name)) > EXPONENT_RANGE:
            raise ValueError(f"{name} = {getattr(cfg, name)} is outside [-{EXPONENT_RANGE}, {EXPONENT_RANGE}]")
    if cfg.family in ("M51", "M52F") and cfg.k not in KS:
        raise ValueError(f"{cfg.family} needs k in {KS}, got {cfg.k}")
    if cfg.family == "M52" and cfg.k != 0:
        raise ValueError(f"M52 has no rank cap and needs k == 0, got {cfg.k}")
    if cfg.family == "M52" and not beyond_grid and cfg.eT not in TAU_GRID[scale]:
        raise ValueError(f"M52 at scale {scale} needs eT in {TAU_GRID[scale]}, got {cfg.eT}")
    if cfg.family == "M51" and (cfg.eR, cfg.eT) != (0, 0):
        raise ValueError("M51 has no residual: eR and eT must be 0")
    if cfg.family == "M52" and cfg.eF != 0:
        raise ValueError("M52 has no factors: eF must be 0")
    if cfg.family == "M52F" and cfg.eT != 0:
        raise ValueError("M52F has no threshold: eT must be 0")
    return cfg


def _exponent(v) -> str:
    return f"{v:+.1f}" if _half_step(v) else f"{int(v):+d}"


def config_key(cfg: Config) -> str:
    """"M51_k8_F+0_S+0", "M52_R+0_T-2_S+0" or "M52F_k8_F+0_R+0_S+0"; a half-step eT reads "T-2.5"."""
    return "_".join([cfg.family, *(f"k{cfg.k}" if f == "k" else f"{f}{_exponent(getattr(cfg, FIELD[f]))}" for f in KEY_FIELDS[cfg.family])])


def parse_key(key: str) -> Config:
    """The Config whose config_key is key."""
    family, *tokens = key.split("_")
    if family not in KEY_FIELDS or len(tokens) != len(KEY_FIELDS[family]):
        raise ValueError(f"not a configuration key: {key!r}")
    values = {}
    for field, token in zip(KEY_FIELDS[family], tokens):
        pattern = r"k(\d+)" if field == "k" else re.escape(field) + (r"([+-]\d+(?:\.5)?)" if field == "T" else r"([+-]\d+)")
        m = re.fullmatch(pattern, token)
        if m is None:
            raise ValueError(f"not a configuration key: {key!r}")
        values[FIELD[field]] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    return Config(family, **values)


class Setup(NamedTuple):
    """tune.Setup on a set of training games, plus what M5 adds: the champions seen in each role, mu^EB,
    the SHA-256 of the training rowids in setup order, and where mu^EB came from."""
    base: tune.Setup
    seen: np.ndarray
    mu_eb: np.ndarray
    games_sha: str
    info: dict


def games_sha(rowid: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rowid, dtype=np.int64).tobytes()).hexdigest()


def _setup(base: tune.Setup, mu_eb) -> Setup:
    seen = sp.role_counts(base.layout, base.column_counts) > 0
    if mu_eb is None:
        mu, info = np.asarray(base.pen["group_lambda"], dtype=np.float64), {"mu_source": "lambda_eb"}
    else:
        mu, info = np.asarray(mu_eb, dtype=np.float64), {"mu_source": "given"}
    return Setup(base, seen, mu, games_sha(base.data.rowid), info)


def make_setup(data: q14.Data, reference_tau2, threads: int, mu_eb=None) -> Setup:
    """The setup of the whole training fold of data, with tune.setup's hard check of tau2 against the Q1.3
    benchmark."""
    return _setup(tune.setup(data, reference_tau2, threads), mu_eb)


def subset(source, rowid_mask: np.ndarray, threads: int | None = None) -> Setup:
    """A setup on the training games of source (a Setup or a q14.Data) where rowid_mask is True, with counts,
    lambda^EB, column counts, seen, mu^EB := lambda^EB and games_sha all from those games (§7.7 rules 1, 2
    and 4). The validation fold is unchanged."""
    data = source.base.data if isinstance(source, Setup) else source
    threads = threads or (source.base.threads if isinstance(source, Setup) else 1)
    mask = np.asarray(rowid_mask, dtype=bool)
    fold = q14.Fold(*(a[mask] for a in data.train))
    sub = data._replace(train=fold, rowid=data.rowid[mask])
    layout = logistic.Layout(*data.shape[:2])
    counts = counting.count(*fold, data.shape)
    pen, _ = q14.penalties(counts, counting.tau2(counts, q14.EB_PRIOR))
    cc = logistic.column_counts(layout, fold.champ, fold.patch, threads)
    return _setup(tune.Setup(sub, layout, counts, pen, cc, [], threads), None)


def spec_for(s: Setup, cfg: Config) -> lowrank.Spec:
    """The lowrank.Spec of a configuration on setup s."""
    pen = s.base.pen
    lam = np.asarray(pen["group_lambda"], dtype=np.float64)
    gamma, mu = None, np.zeros(len(GROUPS))
    if cfg.family in ("M51", "M52F"):
        gamma = lowrank.factor_gamma(lam, 2.0 ** cfg.eF)
    if cfg.family in ("M52", "M52F"):
        mu = 2.0 ** cfg.eR * s.mu_eb
    if cfg.family == "M52":
        gamma = lowrank.threshold(s.seen, mu, 2.0 ** cfg.eT) * mu
    return lowrank.make_spec(s.base.layout, FAMILIES[cfg.family], cfg.k, s.seen, 2.0 ** cfg.eS * pen["strength_lambda"],
                             gamma, mu)


def spec_sha(spec: lowrank.Spec) -> str:
    h = hashlib.sha256(json.dumps([list(spec.layout), spec.form, spec.k, spec.strength_lambda]).encode())
    for a in (spec.seen.astype(np.uint8), spec.gamma, spec.mu):
        h.update(np.ascontiguousarray(a, dtype=np.float64 if a.dtype != np.uint8 else np.uint8).tobytes())
    return h.hexdigest()


def spec_summary(spec: lowrank.Spec) -> dict:
    return {"form": spec.form, "k": spec.k, "strength_lambda": spec.strength_lambda, "gamma": spec.gamma.tolist(),
            "mu": spec.mu.tolist(), "sha256": spec_sha(spec)}


def train_problem(s: Setup, spec: lowrank.Spec) -> logistic.Problem:
    """The data pass's Problem: LR3's blocks on the setup's training games, strength penalty only."""
    return lowrank.data_problem(spec, tune.problem(s.base, "LR3", {}))


def validate(s: Setup, spec: lowrank.Spec, phi: np.ndarray) -> float:
    """Mean validation log loss of theta(spec, phi)."""
    return tune.validate(s.base, "LR3", lowrank.theta(spec, phi))


class Reference(NamedTuple):
    """An LR3 coefficient vector that starts a fit: its store key and the games it was fitted on."""
    theta: np.ndarray
    key: str | None
    games_sha: str


def _start_info(kind: str, key: str | None, values: np.ndarray, games: str) -> dict:
    digest = hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()
    return {"kind": kind, "key": key, "theta_sha256": digest, "games_sha": games}


def spectral_start(spec: lowrank.Spec, ref: Reference) -> tuple[np.ndarray, dict]:
    """Factor forms: the strengths of ref with its tables' main effects moved in, and the balanced factors
    of each centred table's rank-k (lane 2k) truncation, R = 0. Convex: ref itself."""
    layout = spec.layout
    if not lowrank.FORMS[spec.form].factors:
        return np.array(ref.theta, dtype=np.float64), _start_info("reference", ref.key, ref.theta, ref.games_sha)
    moved = lowrank.move_main_effects(layout, ref.theta, spec.seen)
    factors = np.zeros((len(GROUPS), 2, layout.champions, spec.k))
    for g in range(len(GROUPS)):
        factors[g] = sp.spectral_start(lowrank.centre(spec, g, sp.table(layout, moved, g)), spec.k, sp.is_lane(g))
    return lowrank.pack(spec, moved[:layout.strength_size], factors), _start_info("spectral", ref.key, ref.theta, ref.games_sha)


def random_start(spec: lowrank.Spec, ref: Reference, seed: int) -> tuple[np.ndarray, dict]:
    """ref's strengths with its main effects moved in, factors N(0, RANDOM_SCALE^2) from
    default_rng([seed, g]) for group g, R = 0."""
    layout = spec.layout
    moved = lowrank.move_main_effects(layout, ref.theta, spec.seen)
    factors = np.stack([np.random.default_rng([seed, g]).normal(0.0, RANDOM_SCALE, (2, layout.champions, spec.k))
                        for g in range(len(GROUPS))])
    return lowrank.pack(spec, moved[:layout.strength_size], factors), _start_info(f"random{seed}", ref.key, ref.theta, ref.games_sha)


def from_lowrank(spec_f: lowrank.Spec, phi_m51: np.ndarray, record_m51: dict) -> tuple[np.ndarray, dict]:
    """M5.2F's start: M5.1's strengths and factors, R = 0 (§7.3)."""
    s, f, _ = lowrank.parts(spec_f._replace(form="lowrank"), phi_m51)
    return lowrank.pack(spec_f, s, f), _start_info("from_lowrank", record_m51["key"], phi_m51, record_m51["games_sha"])


class Trace:
    """A fit's access to its objective, duck-typing q14.Recorder for q14.lbfgs. It counts passes, keeps the
    optimizer's seconds and splits them between the data pass and the host maps, and keeps a trace point
    per iteration. A trace point, its validation loss and any pass it needs run with the clock stopped
    and count as no pass. With a reference F, validation is scored only within q14.VALIDATE_GAP per game
    of it, and at the final point."""

    def __init__(self, spec: lowrank.Spec, data_pass, n: int, validate=None, reference: float | None = None):
        self.spec, self.data_pass, self.n, self.validate, self.reference = spec, data_pass, n, validate, reference
        self.passes = 0.0
        self.seconds = self.pass_seconds = self.map_seconds = 0.0
        self.trace: list[dict] = []
        self.phi = None
        self._recent = deque(maxlen=4)
        self._since = time.perf_counter()

    def _timed_pass(self, theta):
        start = time.perf_counter()
        out = self.data_pass(theta)
        self.pass_seconds += time.perf_counter() - start
        return out

    def loss_grad(self, phi: np.ndarray) -> tuple[float, np.ndarray]:
        self.passes += 1
        start, before = time.perf_counter(), self.pass_seconds
        f, g = lowrank.objective(self.spec, self._timed_pass, phi)
        self.map_seconds += time.perf_counter() - start - (self.pass_seconds - before)
        self._recent.append((phi.copy(), f, g))
        return f, g

    def count(self, amount: float) -> None:
        self.passes += amount

    def point(self, phi: np.ndarray, final: bool = False) -> None:
        self.seconds += time.perf_counter() - self._since
        known = next(((f, g) for x, f, g in self._recent if np.array_equal(x, phi)), None)
        f, g = known if known is not None else lowrank.objective(self.spec, self.data_pass, phi)
        near = self.reference is None or (f - self.reference) / self.n <= q14.VALIDATE_GAP
        score = self.validate is not None and (near or final)
        self.trace.append({"passes": self.passes, "seconds": self.seconds, "f": f, "grad_norm": float(np.linalg.norm(g)),
                           "validation": self.validate(phi) if score else None})
        self.phi = np.array(phi, dtype=np.float64)
        self._since = time.perf_counter()

    def close(self, phi: np.ndarray) -> dict:
        """The run's record, ending with a trace point at phi unless no pass has run since the last one."""
        if self.trace[-1]["passes"] != self.passes:
            self.point(phi, final=True)
        elif self.trace[-1]["validation"] is None and self.validate is not None:
            self.trace[-1]["validation"] = self.validate(phi)
        last = self.trace[-1]
        per = (lambda x: x / last["passes"] if last["passes"] else None)
        return {"passes": last["passes"], "seconds": last["seconds"], "seconds_per_pass": per(last["seconds"]),
                "data_pass_seconds_per_pass": per(self.pass_seconds), "maps_seconds_per_pass": per(self.map_seconds),
                "trace": self.trace}


def _partial_paths(store: tune.Store, key: str) -> tuple[Path, Path]:
    return store.root / f"{key}.partial.npy", store.root / f"{key}.partial.json"


def put_partial(store: tune.Store, key: str, record: dict, phi: np.ndarray) -> None:
    """A mid-fit checkpoint as <key>.partial.npy and .json, written as tune.Store.put writes a fit."""
    p, j = _partial_paths(store, key)
    p_tmp, j_tmp = p.with_name(p.name + ".tmp"), j.with_name(j.name + ".tmp")
    with open(p_tmp, "wb") as f:
        np.save(f, phi)
    os.replace(p_tmp, p)
    j_tmp.write_text(json.dumps({**record, "phi_sha256": sha256(p)}, default=_plain), encoding="utf-8")
    os.replace(j_tmp, j)


def partial(store: tune.Store, key: str) -> tuple[dict, np.ndarray] | None:
    """The checkpoint of key and its phi, or None if absent or its SHA-256 does not match."""
    p, j = _partial_paths(store, key)
    if not (p.exists() and j.exists()):
        return None
    r = json.loads(j.read_text(encoding="utf-8"))
    return (r, np.load(p)) if sha256(p) == r.get("phi_sha256") else None


def drop_partial(store: tune.Store, key: str) -> None:
    p, j = _partial_paths(store, key)
    j.unlink(missing_ok=True)
    p.unlink(missing_ok=True)


def _plain(o):
    return o.tolist() if isinstance(o, np.ndarray) else o.item() if hasattr(o, "item") else str(o)


def vector_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def code_sha(files: tuple[str, ...] = FILES) -> str:
    """One SHA-256 over the SHA-256 of each file a result depends on."""
    return hashlib.sha256(json.dumps({f: sha256(REPO / f) for f in files}, sort_keys=True).encode()).hexdigest()


def device_of(data_pass) -> str:
    """"cuda" for a DevicePass on a CUDA device, else "cpu"."""
    return data_pass.device.type if isinstance(data_pass, m5_torch.DevicePass) else "cpu"


def fingerprint(s: Setup, unit: dict, device: str) -> dict:
    """What a stored result depends on: the dataset manifests, the training games, the thread count, the
    device its passes ran on, the code, the library versions (torch's only on CUDA, the one place it
    computes), and unit, the result's own inputs. JSON-plain, so a fingerprint read back from a record
    equals a fresh one."""
    import scipy
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}
    if device == "cuda":
        env.update(m5_torch.versions())
    data = hashlib.sha256(json.dumps(s.base.data.sources, sort_keys=True, default=str).encode()).hexdigest()
    fp = {"data_sha256": data, "games_sha": s.games_sha, "threads": s.base.threads, "device": device,
          "code_sha256": code_sha(), "environment": env, **unit}
    return json.loads(json.dumps(fp, default=_plain))


def reuse(store: tune.Store, key: str, fp: dict, log=None) -> tuple[np.ndarray, dict] | None:
    """The stored result of key and its vector if its fingerprint equals fp, else None, logging the fields
    that differ."""
    r = store.record(key)
    if r is None:
        return None
    old = r.get("fingerprint") or {}
    if old == fp:
        if log is not None:
            log(f"{key}: reused, fingerprint matches")
        return store.theta(key), r
    if log is not None:
        log(f"{key}: stored result not reused, its fingerprint differs in "
            f"{sorted(k for k in fp.keys() | old.keys() if old.get(k) != fp.get(k))}")
    return None


def fit_key(cfg_key: str, kind: str, rule: float | None) -> str:
    return f"{cfg_key}_{kind}_{'tight' if rule is None else 'early'}"


def fit(s: Setup, spec: lowrank.Spec, cfg_key: str, phi0: np.ndarray, start_info: dict, rule: float | None = None,
        data_pass=None, store: tune.Store | None = None, checkpoint_every: int = 0, max_passes: int = TIGHT_PASSES,
        phi_ref: np.ndarray | None = None, log=None, probe: float | None = None) -> tuple[np.ndarray, dict]:
    """One preconditioned L-BFGS fit, to the tight stop when rule is None, else until OD-18's rule triggers.
    The diagonal scaling uses the factors of phi_ref (default phi0). With a store, a finished fit of the
    same key and fingerprint is returned as stored, and a new fit is saved there; with checkpoint_every as
    well, phi is saved every checkpoint_every iterations, and a saved checkpoint with the same fingerprint
    resumes the fit. probe, with rule None, is D-123's adoption test: the tight fit keeps the iterate at which
    OD-18's rule with threshold probe first triggers and records, under early_stop_probe, its F and validation
    gaps to the tight end against D-064's limits (tune.TARGET_GAP, tune.TARGET_VALIDATION)."""
    if start_info["games_sha"] != s.games_sha:
        raise ValueError(f"start {start_info['kind']} was fitted on games {start_info['games_sha'][:12]}..., not this "
                         f"setup's {s.games_sha[:12]}... (§7.7 rule 1)")
    if probe is not None and rule is not None:
        raise ValueError("the early-stop probe runs on a tight fit (rule None)")
    key = fit_key(cfg_key, start_info["kind"], rule)
    n = len(s.base.data.train.y)
    data_pass = data_pass or lowrank.cpu_pass(train_problem(s, spec), s.base.threads)
    unit = {"result": "fit", "spec_sha256": spec_sha(spec), "start": start_info, "rule": rule, "max_passes": max_passes,
            "phi_ref_sha256": None if phi_ref is None else vector_sha(phi_ref)}
    if probe is not None:
        unit["probe"] = probe
    fp = fingerprint(s, unit, device_of(data_pass))
    if store is not None and (hit := reuse(store, key, fp, log)) is not None:
        return hit
    phi_ref = phi0 if phi_ref is None else phi_ref
    resumed = partial(store, key) if store is not None else None
    if resumed is not None and resumed[0].get("fingerprint") != fp:
        resumed = None
    done = resumed[0] if resumed else {"iteration": 0, "passes": 0.0, "seconds": 0.0}
    trace = Trace(spec, data_pass, n)
    hit = {"probe": (resumed[0].get("probe_hit") if resumed else None)}

    def save(tr: Trace) -> None:
        it = len(tr.trace) - 1
        put_partial(store, key, {"key": key, "iteration": done["iteration"] + it, "passes": done["passes"] + tr.passes,
                                 "seconds": done["seconds"] + tr.seconds, "f": tr.trace[-1]["f"],
                                 "start_info": start_info, "fingerprint": fp, "probe_hit": hit["probe"]}, tr.phi)

    def stop(tr: Trace) -> bool:
        it = len(tr.trace) - 1
        if probe is not None and hit["probe"] is None and tune.triggered(tr.trace, n, probe):
            hit["probe"] = {"iteration": done["iteration"] + it, "passes": done["passes"] + tr.passes, "f": tr.trace[-1]["f"],
                            "validation": validate(s, spec, tr.phi)}
        if store is not None and checkpoint_every and it > 0 and it % checkpoint_every == 0:
            save(tr)
        if WATCHDOG is not None:
            WATCHDOG.poll()
        return rule is not None and tune.triggered(tr.trace, n, rule)

    try:
        phi, info = q14.lbfgs(trace, resumed[1] if resumed else phi0, lowrank.diagonal(spec, s.base.column_counts, phi_ref),
                              max_passes, stop)
    except (KeyboardInterrupt, m5_guard.Interrupt) as e:
        # D-122: an interrupted fit keeps its last iterate as a checkpoint, so a rerun resumes it.
        if store is not None and trace.phi is not None and len(trace.trace) > 1:
            save(trace)
            if log is not None:
                log(f"{key}: interrupted at iteration {done['iteration'] + len(trace.trace) - 1}; checkpoint saved")
        raise m5_guard.Interrupt(str(e) or "Ctrl+C") from e
    run = trace.close(phi)
    last = run["trace"][-1]
    record = {"key": key, "config": cfg_key, "mode": "tight" if rule is None else "early", "rule": rule,
              "spec": spec_summary(spec), "start_info": start_info, "games": n, "games_sha": s.games_sha,
              "device": fp["device"], "fingerprint": fp, **info,
              "iterations": info["iterations"] + done["iteration"], "passes": run["passes"] + done["passes"],
              "seconds": run["seconds"] + done["seconds"]}
    record.update({"seconds_per_pass": record["seconds"] / record["passes"] if record["passes"] else None,
                   "data_pass_seconds_per_pass": run["data_pass_seconds_per_pass"],
                   "maps_seconds_per_pass": run["maps_seconds_per_pass"], "f": last["f"], "f_per_game": last["f"] / n,
                   "grad_norm": last["grad_norm"], "validation": validate(s, spec, phi), "trace": tune.compact(run["trace"]),
                   "diagnostics": diagnostics(s, spec, phi, data_pass), "resumed": resumed is not None})
    if probe is not None:
        record["early_stop_probe"] = probe_verdict(probe, hit["probe"], record, n)
    if resumed is not None:
        record["resumed_from_iteration"] = done["iteration"]
        phi, record = confirm(s, spec, cfg_key, phi, record, data_pass)
    record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if store is not None:
        store.put(record, phi)
        drop_partial(store, key)
    return phi, record


def probe_verdict(rule: float, trigger: dict | None, record: dict, n: int) -> dict:
    """D-064's adoption test on one tight fit (D-123): where OD-18's rule would have stopped it, (F - F*) / N at most
    tune.TARGET_GAP and |validation - validation*| at most tune.TARGET_VALIDATION. A rule that never triggered before
    the tight stop would have stopped at the same point, so it passes with zero gaps."""
    if trigger is None:
        return {"rule": rule, "triggered": False, "iteration": None, "f_gap_per_game": 0.0, "validation_gap": 0.0,
                "passed": True, "fraction_of_passes": 1.0}
    f_gap, v_gap = (trigger["f"] - record["f"]) / n, abs(trigger["validation"] - record["validation"])
    return {"rule": rule, "triggered": True, "iteration": trigger["iteration"], "passes": trigger["passes"],
            "fraction_of_passes": trigger["passes"] / record["passes"] if record["passes"] else None, "f_gap_per_game": f_gap,
            "validation_gap": v_gap, "f_limit": tune.TARGET_GAP, "validation_limit": tune.TARGET_VALIDATION,
            "passed": bool(f_gap <= tune.TARGET_GAP and v_gap <= tune.TARGET_VALIDATION)}


def _poll(*_) -> bool:
    """A stop callback that never stops a run but lets the watchdog interrupt it (D-122)."""
    if WATCHDOG is not None:
        WATCHDOG.poll()
    return False


def restart(s: Setup, spec: lowrank.Spec, phi: np.ndarray, record: dict, data_pass=None) -> tuple[dict, np.ndarray]:
    """§5.2's check: RESTART_ITERATIONS L-BFGS iterations from an empty memory must move the validation loss
    by less than tune.RESTART_TOLERANCE nats per game."""
    n = len(s.base.data.train.y)
    trace = Trace(spec, data_pass or lowrank.cpu_pass(train_problem(s, spec), s.base.threads), n)
    phi2, info = q14.lbfgs(trace, phi, lowrank.diagonal(spec, s.base.column_counts, phi), stop=_poll, options=tune.RESTART_OPTIONS)
    run = trace.close(phi2)
    val2 = validate(s, spec, phi2)
    return {**info, "passes": run["passes"], "seconds": run["seconds"], "f_before": record["f"], "f_after": run["trace"][-1]["f"],
            "f_change_per_game": (record["f"] - run["trace"][-1]["f"]) / n, "validation_before": record["validation"],
            "validation_after": val2, "validation_change": abs(val2 - record["validation"]),
            "max_phi_change": float(np.abs(phi2 - phi).max()), "ok": abs(val2 - record["validation"]) < tune.RESTART_TOLERANCE}, phi2


def confirm(s: Setup, spec: lowrank.Spec, cfg_key: str, phi: np.ndarray, record: dict, data_pass=None) -> tuple[np.ndarray, dict]:
    """D-069's protocol for a final fit: the restart check, and while it fails, L-BFGS on to the tight stop from
    the restart's end point and the check again, at most tune.RESTART_ROUNDS checks. On small worlds a first
    round moved validation by up to 4.4e-9 while F moved by rounding only, and later rounds by far less, so
    one failed round alone is not a failed fit (Q1.4_M5 C1.6)."""
    rounds = []
    for _ in range(tune.RESTART_ROUNDS):
        chk, phi2 = restart(s, spec, phi, record, data_pass)
        rounds.append(chk)
        if chk["ok"] or len(rounds) == tune.RESTART_ROUNDS:
            break
        phi, more = fit(s, spec, cfg_key, phi2, record["start_info"], data_pass=data_pass)
        record = {**record, **{k: more[k] for k in ("message", "status", "f", "f_per_game", "grad_norm", "validation",
                                                    "diagnostics")},
                  "iterations": record["iterations"] + chk["iterations"] + more["iterations"],
                  "passes": record["passes"] + chk["passes"] + more["passes"],
                  "seconds": record["seconds"] + chk["seconds"] + more["seconds"]}
    return phi, {**record, "restart": rounds[-1], "restart_rounds": rounds}


def diagnostics(s: Setup, spec: lowrank.Spec, phi: np.ndarray, data_pass=None) -> dict:
    """The certificate on the data gradient, balance, fitted ranks, the objective's gradient norm and F per game."""
    data_pass = data_pass or lowrank.cpu_pass(train_problem(s, spec), s.base.threads)
    f, g = data_pass(lowrank.theta(spec, phi))
    pv, pg = lowrank.penalty(spec, phi)
    grad = lowrank.pullback(spec, phi, g) + pg
    return {"certificate": lowrank.certificate(spec, g).tolist(), "balance": lowrank.balance(spec, phi).tolist(),
            "ranks": lowrank.ranks(spec, phi).tolist(), "grad_norm": float(np.linalg.norm(grad)),
            "f_per_game": (f + pv) / len(s.base.data.train.y)}


def batch_gradient(spec: lowrank.Spec, problem: logistic.Problem, phi: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Adam's minibatch gradient in mean form, (1/B) [pullback(G_batch) + (B/N) grad penalty(phi)], with
    G_batch from LR3's pass on the batch with the strength penalty scaled by B/N (q14.batch_gradient)."""
    g = q14.batch_gradient(problem, lowrank.theta(spec, phi), rows)
    return lowrank.pullback(spec, phi, g) + lowrank.penalty(spec, phi)[1] / len(problem.y)


def adam(trace: Trace, s: Setup, spec: lowrank.Spec, phi0: np.ndarray, lr: float, epochs: int = ADAM_EPOCHS,
         batch: int = ADAM_BATCH, decay_epochs: int = ADAM_DECAY, seed: int = 0) -> tuple[np.ndarray, dict]:
    """q14.adam on phi: Adam at rate lr for epochs - decay_epochs epochs, then decaying linearly to 0. Epoch e
    visits the games in the keyed order default_rng([seed, e]). A batch counts as B / N passes. One trace
    point per epoch."""
    problem = train_problem(s, spec)
    n = len(problem.y)
    per_epoch = -(-n // batch)
    steps, decay_from = epochs * per_epoch, (epochs - decay_epochs) * per_epoch
    phi = np.array(phi0, dtype=np.float64)
    m, v = np.zeros_like(phi), np.zeros_like(phi)
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    trace.point(phi)
    for epoch in range(epochs):
        order = np.random.default_rng([seed, epoch]).permutation(n)
        for start in range(0, n, batch):
            rows = order[start:start + batch]
            g = batch_gradient(spec, problem, phi, rows)
            trace.count(len(rows) / n)
            step += 1
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            rate = lr * min(1.0, (steps - step + 1) / max(steps - decay_from, 1))
            phi -= rate * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps)
        trace.point(phi)
    return phi, {"message": f"{epochs} epochs of {per_epoch} batches", "status": 0, "iterations": step, "evaluations": step}


def exact_prediction(counts: counting.Counts, L: np.ndarray, prior: float = q14.EB_PRIOR) -> np.ndarray:
    """(25, K, K) predicted wins of every pooled cell with L added to each game's strength log-odds: sum_p n_p
    sigmoid(logit e_p + L), with e_p the cell's expectation from patch p's counting strengths (pooled._sums) and L
    read from x's team as in residual_tau2. Its first-order expansion in L is E + L D, the linear prediction (D-111)."""
    S = counting.strength(counts.strength_n, counts.strength_w, prior)
    out = np.empty(counts.pair_n.shape[:1] + counts.pair_n.shape[2:])
    for g, (a, b, enemy) in enumerate(GROUPS):
        e = counting.expected(S[:, a, :, None], S[:, b, None, :], enemy)
        out[g] = (counts.pair_n[g] * sigmoid(logit(e) + L[g][None])).sum(0)
    return out


def residual_tau2(counts: counting.Counts, L: np.ndarray, prior: float = q14.EB_PRIOR, exact: bool = False) -> np.ndarray:
    """Each group's between-cell variance of pooled win rates around the strength expectation plus L's
    one-step prediction L D / N, by the method of moments over pooled cells with at least MIN_TAU_GAMES
    games (§5.4). L is (25, K, K) full tables (lanes full antisymmetric), read at the pooled cell (x in role
    a, y in role b) from x's team. With L = 0 this is pooled.tau2. exact replaces E + L D by exact_prediction,
    D-111's alternative."""
    N, W, E, D = pooled._sums(counts, prior)
    pred = exact_prediction(counts, L, prior) if exact else E + L * D
    out = np.full(len(GROUPS), counting.TAU_FLOOR)
    for g in range(len(GROUPS)):
        ok = N[g] >= counting.MIN_TAU_GAMES
        if ok.any():
            n = N[g][ok]
            q = W[g][ok] / n
            d2 = (q - pred[g][ok] / n) ** 2 - q * (1 - q) / n
            out[g] = max(float(np.sum(n * d2) / n.sum()), counting.TAU_FLOOR)
    return out


def residual_eb(counts_a, counts_b, L_a, L_b, L_a_in, L_b_in, prior: float = q14.EB_PRIOR, exact: bool = False) -> dict:
    """§5.4's bracket on the residual variance. Cross-fitted: each half's residuals against the other half's
    L; in-sample: against its own. mu_eb = 1 / (16 tau2_cross) sets the residual penalty; share is the part
    of the pooled between-cell variance the shared structure holds. exact uses exact_prediction (D-111)."""
    cross = (residual_tau2(counts_b, L_a, prior, exact) + residual_tau2(counts_a, L_b, prior, exact)) / 2
    inside = (residual_tau2(counts_a, L_a_in, prior, exact) + residual_tau2(counts_b, L_b_in, prior, exact)) / 2
    pooled_ = (pooled.tau2(counts_a, prior) + pooled.tau2(counts_b, prior)) / 2
    return {"tau2_cross": cross, "tau2_in": inside, "tau2_pooled": pooled_, "mu_eb": 1 / (16 * cross),
            "mu_in": 1 / (16 * inside), "share": 1 - cross / pooled_}


class Context(NamedTuple):
    """What every stage reads: the arguments, the log, the full-fold setup (None in a smoke run, so no stage
    can fit on the full fold), the subsample setup, the stage folder, the fit store, the hard checks so far,
    and whether the GPU path runs for the subsample stages and for the full fit."""
    args: argparse.Namespace
    log: tune.Log
    s: Setup | None
    sub: Setup | None
    c2: Path
    store: tune.Store
    hard: list
    gpu: bool
    full_gpu: bool


def _sizes(cx: Context) -> dict:
    smoke = cx.args.smoke
    return {"adam_epochs": SMOKE_ADAM_EPOCHS if smoke else ADAM_EPOCHS, "max_passes": TIGHT_PASSES}


def subsample_lr3(cx: Context) -> tuple[Reference, dict]:
    """LR3 at the selected penalties on the subsample, fitted tight from its counting solution and stored."""
    sub = cx.sub
    key = f"lr3_g{len(sub.base.data.train.y)}_" + tune.key("LR3", SELECTED, "tight")
    fp = fingerprint(sub, {"result": "lr3", "exps": SELECTED, "start": "counting solution of the subsample"}, "cpu")
    hit = reuse(cx.store, key, fp, cx.log)
    if hit is None:
        theta, r = tune.fit(sub.base, "LR3", SELECTED, tune.counting_start(sub.base, "LR3"), None,
                            "counting solution of the subsample")
        r.update(key=key, games=len(sub.base.data.train.y), games_sha=sub.games_sha, device="cpu", fingerprint=fp,
                 finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        cx.store.put(r, theta)
        cx.log(f"subsample LR3 {key}: {r['passes']:.0f} passes, {r['seconds']:.1f} s")
        hit = theta, r
    return Reference(hit[0], key, sub.games_sha), hit[1]


def ensure(cx: Context, s: Setup, spec: lowrank.Spec, cfg_key: str, start: tuple[np.ndarray, dict], **kw) -> tuple[np.ndarray, dict]:
    """fit with the context's store: the stored fit of this configuration and start if its fingerprint
    matches, else a new fit, stored, with a checkpoint every CHECKPOINT_EVERY iterations (D-122)."""
    kw.setdefault("checkpoint_every", CHECKPOINT_EVERY)
    phi, r = fit(s, spec, cfg_key, *start, store=cx.store, log=cx.log, **kw)
    cx.log(f"fit {r['key']} on {r['device']}: {r['passes']:.0f} passes, {r['seconds']:.1f} s, F/N {r['f_per_game']:.10f}, "
           f"{r['message']}")
    return phi, r


def lr3_limit_spec(sub: Setup, theta3: np.ndarray, exps: dict = SELECTED) -> lowrank.Spec:
    """H-C with mu = the group lambda of LR3 at exps (default the selected) and tau twice each centred table's largest
    singular value plus 1, so tau lies above every singular value of theta3's tables."""
    lam = np.array([2.0 ** exps[BLOCK_CLASS[b]] for b in GROUP_BLOCK]) * np.asarray(sub.base.pen["group_lambda"])
    probe = lowrank.make_spec(sub.base.layout, "convex", 0, sub.seen, 1.0, np.ones(len(GROUPS)), lam)
    top = np.array([np.linalg.svd(lowrank.centre(probe, g, sp.table(sub.base.layout, theta3, g)), compute_uv=False)[0]
                    for g in range(len(GROUPS))])
    return probe._replace(strength_lambda=2.0 ** exps["S"] * sub.base.pen["strength_lambda"], gamma=(2 * top + 1) * lam)


def gpu_compare(problem: logistic.Problem, cases: dict, threads: int = 1, gpu=None) -> dict:
    """CPU against GPU passes at each theta of cases {name: theta}, and two GPU passes against each other. The
    gradient is judged by C2.1's criteria (D-120): each component within m5_torch.gradient_bound, the summation
    bound of its own terms, and the difference's norm within GPU_NORM_RELATIVE of the gradient's. §9.4's
    per-component ratio (1e-10 |g| + 1e-14) is kept as gradient_ratio, a diagnostic: it fails at stationary
    points for any reordering of the sum, the CPU against itself included (C2.5). gpu, if given, is a DevicePass on
    problem's games, reused instead of a second copy of the games on the device."""
    cpu = lowrank.cpu_pass(problem, threads)
    gpu = m5_torch.DevicePass(problem, "cuda") if gpu is None else gpu.with_penalty(problem.penalty)
    out = {}
    for name, theta in cases.items():
        f_c, g_c = cpu(theta)
        f_g, g_g = gpu(theta)
        f_g2, g_g2 = gpu(theta)
        A, n = m5_torch.summation_scale(problem, theta, threads)
        diff = np.abs(g_g - g_c)
        out[name] = {"f_relative": abs(f_g - f_c) / abs(f_c),
                     "gradient_ratio": float(np.max(diff / (GPU_RELATIVE * np.abs(g_c) + GPU_ABSOLUTE))),
                     "bound_ratio": m5_torch.bound_ratio(g_g, g_c, A, n),
                     "norm_relative": float(np.linalg.norm(g_g - g_c) / np.linalg.norm(g_c)),
                     "bit_identical": bool(f_g == f_g2 and np.array_equal(g_g, g_g2))}
    return out


def gpu_checks(compared: dict) -> list[dict]:
    """The hard checks on gpu_compare's output: F within GPU_F_TOLERANCE relative (§9.4, unchanged), every gradient
    component within its summation bound and the norm of the difference within GPU_NORM_RELATIVE (D-120), and two
    GPU passes bit-identical (§9.4, unchanged)."""
    worst = {k: max(c[k] for c in compared.values()) for k in ("f_relative", "bound_ratio", "norm_relative")}
    return [check("GPU against CPU pass, largest relative F difference", worst["f_relative"], f"at most {GPU_F_TOLERANCE:g}",
                  ok=worst["f_relative"] <= GPU_F_TOLERANCE),
            check("GPU against CPU pass, largest gradient difference over its summation bound 2 gamma_n sum|r z| + "
                  f"{m5_torch.RESIDUAL_ULPS} u n + 2 u |g|", worst["bound_ratio"], "at most 1", ok=worst["bound_ratio"] <= 1),
            check("GPU against CPU pass, norm of the gradient difference over the gradient's", worst["norm_relative"],
                  f"at most {GPU_NORM_RELATIVE:g}", ok=worst["norm_relative"] <= GPU_NORM_RELATIVE),
            check("two GPU passes bit-identical at every theta", all(c["bit_identical"] for c in compared.values()), True)]


def certificate_checks(name: str, cert: dict, allow_cap: bool = False) -> list[dict]:
    """C2.1's optimality checks on a lowrank.certify record (D-119). On the support: the Newton decrements of every
    singular direction of L, summed, at most STATIONARITY_RELATIVE |F|. Off it: the decrement of every direction
    whose certificate exceeds 1 in a group below its rank cap, summed, at most STATIONARITY_RELATIVE |F|. Unless
    allow_cap, no group may bind its rank cap, because then the fit is not the solution of the convex problem."""
    f = abs(cert["f"])
    on, off = cert["stationarity"]["decrement"] / f, cert["off_support"]["decrement"] / f
    out = [check(f"{name}: on-support stationarity, Newton decrements over |F|", on, f"at most {STATIONARITY_RELATIVE:g}",
                 ok=on <= STATIONARITY_RELATIVE),
           check(f"{name}: off-support optimality, decrements of entering directions over |F|", off,
                 f"at most {STATIONARITY_RELATIVE:g}", ok=off <= STATIONARITY_RELATIVE)]
    if not allow_cap:
        out.append(check(f"{name}: groups that bind the rank cap", cert["off_support"]["cap_binds"], []))
    return out


def certificate_summary(cert: dict) -> dict:
    """The parts of a certify record a stage keeps: totals, the duality gap and, per group, rank, cap, the largest
    on-support deviation and its float64 floor, the off-support value, the decrements and the balance excess."""
    groups = [{"rank": gr["rank"], "cap": gr["cap"], "cap_binds": gr["cap_binds"], "off_support": gr["off_support"],
               "off_decrement": gr["off_decrement"], "balance_excess": gr["balance_excess"],
               "on_decrement": sum(x["decrement"] for x in gr["on_support"]),
               "max_deviation": max((x["deviation"] for x in gr["on_support"]), default=None),
               "max_floor": max((x["floor"] for x in gr["on_support"]), default=None),
               "smallest_singular_value": min(gr["singular_values"], default=None)} for gr in cert["groups"]]
    return {k: cert[k] for k in ("games", "f", "f_per_game", "eps_f", "rounding_floor", "threshold", "stationarity",
                                 "off_support", "balance_excess", "original")} | {"duality_gap": cert["duality_gap"],
                                                                                  "groups": groups}


def support_split(spec: lowrank.Spec, grad: np.ndarray, rank: np.ndarray) -> dict:
    """Per group, the certificate split at rank, the number of directions the reference fit keeps: the largest
    |sigma_i / gamma - 1| over those directions, which measures stationarity on the support, and
    sigma_{rank+1} / gamma, the certificate on the directions left out, which must be at most 1 at the optimum."""
    sv = lowrank.certificate_spectrum(spec, grad, int(rank.max()) + 1)
    return {"on_support_deviation": [float(np.abs(sv[g, :r] - 1).max()) if r else None for g, r in enumerate(rank)],
            "off_support": [float(sv[g, r]) for g, r in enumerate(rank)]}


def stage_equivalence(cx: Context) -> dict:
    sub = cx.sub
    n = len(sub.base.data.train.y)
    ref, r3 = subsample_lr3(cx)
    cfg = check_config(Config("M52", eR=0, eT=-2))
    spec_c = spec_for(sub, cfg)
    start_c = spectral_start(spec_c, ref)
    phi_c, rc = ensure(cx, sub, spec_c, config_key(cfg), start_c)
    spec_f = lowrank.make_spec(sub.base.layout, "factorized", EQUIVALENCE_K, sub.seen, spec_c.strength_lambda, spec_c.gamma, spec_c.mu)
    start_f = spectral_start(spec_f, ref)
    phi_f, rf = ensure(cx, sub, spec_f, f"HF_k{EQUIVALENCE_K}_" + config_key(cfg).removeprefix("M52_"), start_f)

    limit = lr3_limit_spec(sub, ref.theta)
    lr3_problem = tune.problem(sub.base, "LR3", SELECTED)
    f_limit = lowrank.objective(limit, lowrank.cpu_pass(lowrank.data_problem(limit, lr3_problem), sub.base.threads), ref.theta)[0]
    f_lr3 = logistic.loss_grad(lr3_problem, ref.theta, sub.base.threads)[0]
    cap = np.array([2 * EQUIVALENCE_K if sp.is_lane(g) else EQUIVALENCE_K for g in range(len(GROUPS))])
    ranks_c = np.array(rc["diagnostics"]["ranks"])
    gap = (rf["f"] - rc["f"]) / n
    cert_c, cert_f = max(rc["diagnostics"]["certificate"]), max(rf["diagnostics"]["certificate"])
    limit_rel = abs(f_limit - f_lr3) / abs(f_lr3)
    cert_hc = lowrank.certify(spec_c, phi_c, train_problem(sub, spec_c), sub.base.threads, poll=_poll)
    cert_hf = lowrank.certify(spec_f, phi_f, train_problem(sub, spec_f), sub.base.threads, poll=_poll)
    hard = [check(f"H-C fitted ranks below the H-F cap ({EQUIVALENCE_K} bipartite, {2 * EQUIVALENCE_K} lanes), largest",
                  int(ranks_c.max()), "every group below its cap", ok=bool(np.all(ranks_c < cap))),
            check("(F_HF - F_HC) / N", gap, f"at most {EQUIVALENCE_GAP:g}", ok=gap <= EQUIVALENCE_GAP),
            *certificate_checks("H-F", cert_hf), *certificate_checks("H-C", cert_hc),
            check("H-F and H-C: same rank in every group by the absolute support rule",
                  [gr["rank"] for gr in cert_hf["groups"]], [gr["rank"] for gr in cert_hc["groups"]]),
            check("H-C at tau above every singular value against LR3 with mu = lambda, relative F difference at the LR3 fit",
                  limit_rel, f"at most {LIMIT_TOLERANCE:g}", ok=limit_rel <= LIMIT_TOLERANCE)]
    for name, r in (("H-C", rc), ("H-F", rf), ("subsample LR3", r3)):
        hard.append(check(f"{name}: not ended by the pass cap", int(r["status"]), "not 1", ok=int(r["status"]) != 1))
    superseded = [check(f"{name} certificate, largest over groups (C2's approved check, superseded by D-119; a diagnostic)",
                        c, f"at most 1 + {CERTIFICATE_TOLERANCE:g}", ok=c <= 1 + CERTIFICATE_TOLERANCE)
                  for name, c in (("H-F", cert_f), ("H-C", cert_c))]
    out = {"games": n, "games_sha": sub.games_sha, "lr3": {k: r3.get(k) for k in ("key", "passes", "seconds", "f_per_game", "validation")},
           "hc": _summary(rc), "hf": _summary(rf), "gap_per_game": gap, "hc_ranks": ranks_c.tolist(), "cap": cap.tolist(),
           "lr3_limit": {"f_hc": f_limit, "f_lr3": f_lr3, "relative": limit_rel, "tau": (limit.gamma / limit.mu).tolist()},
           "certify": {"hc": certificate_summary(cert_hc), "hf": certificate_summary(cert_hf)}, "superseded_checks": superseded}
    data_pass = lowrank.cpu_pass(train_problem(sub, spec_c), sub.base.threads)
    L_f, _ = lowrank.decompose(spec_f, phi_f)
    out["certificate_detail"] = {
        "reference_rank": ranks_c.tolist(),
        "hc": support_split(spec_c, data_pass(lowrank.theta(spec_c, phi_c))[1], ranks_c),
        "hf": support_split(spec_f, data_pass(lowrank.theta(spec_f, phi_f))[1], ranks_c),
        "hf_L_singular_values": [np.linalg.svd(L_f[g], compute_uv=False)[:int(ranks_c[g]) + 1].tolist() for g in range(len(GROUPS))]}
    if cx.gpu:
        rng = np.random.default_rng(0)
        problem = train_problem(sub, spec_c)
        cases = {}
        for form, spec, phi0, phi in (("convex", spec_c, start_c[0], phi_c), ("factorized", spec_f, start_f[0], phi_f)):
            cases.update({f"{form} start": lowrank.theta(spec, phi0), f"{form} fitted": lowrank.theta(spec, phi),
                          f"{form} random": lowrank.theta(spec, phi + rng.normal(0.0, 1e-2, len(phi)))})
        out["gpu"] = gpu_compare(problem, cases, sub.base.threads)
        hard += gpu_checks(out["gpu"])
        worst_g = max(c["gradient_ratio"] for c in out["gpu"].values())
        out["superseded_checks"].append(check(f"GPU against CPU pass, largest gradient difference over {GPU_RELATIVE:g} |g| + "
                                              f"{GPU_ABSOLUTE:g} (§9.4, superseded by D-120; a diagnostic)", worst_g, "at most 1",
                                              ok=worst_g <= 1))
    else:
        out["gpu"] = ("skipped: CUDA requested but unavailable, CPU fallback allowed" if cx.args.device == "cuda"
                      else "skipped: --device cpu")
    cx.hard.extend(hard)
    return out


def _summary(r: dict) -> dict:
    keep = ("key", "games", "device", "message", "status", "iterations", "passes", "seconds", "seconds_per_pass",
            "data_pass_seconds_per_pass", "maps_seconds_per_pass", "f", "f_per_game", "grad_norm", "validation")
    return {**{k: r.get(k) for k in keep}, "certificate_max": max(r["diagnostics"]["certificate"]),
            "balance_max": max(r["diagnostics"]["balance"]), "ranks": r["diagnostics"]["ranks"]}


def _run(trace: Trace, phi: np.ndarray, info: dict, start: dict, n: int) -> dict:
    run = trace.close(phi)
    return {"start": start, **info, **{k: v for k, v in run.items() if k != "trace"},
            "games_per_second": n * run["passes"] / run["seconds"] if run["seconds"] else None,
            "peak_private_mb": peak_memory_mb().get("peak_private_mb"), "f": run["trace"][-1]["f"],
            "validation": run["trace"][-1]["validation"], "trace": tune.compact(run["trace"]),
            "trace_validation": [p["validation"] for p in run["trace"]]}


def _target(run: dict, f_star: float, val_star: float, n: int) -> dict | None:
    for (passes, seconds, f, _), val in zip(run["trace"], run["trace_validation"]):
        if (f - f_star) / n <= tune.TARGET_GAP and val is not None and abs(val - val_star) <= tune.TARGET_VALIDATION:
            return {"passes": passes, "seconds": seconds}
    return None


def _starts(spec: lowrank.Spec, runs: dict, finals: dict, n: int) -> dict:
    """Each random start's CPU L-BFGS fit against the spectral start's: F per game, validation loss and the
    largest difference of any table cell, the initialization sensitivity of HM6 at the benchmark's size."""
    base, size = "lbfgs_spectral_cpu", spec.layout.strength_size
    tables = lowrank.theta(spec, finals[base])[size:]
    return {name: {"f_gap_per_game": (runs[name]["f"] - runs[base]["f"]) / n,
                   "validation_difference": runs[name]["validation"] - runs[base]["validation"],
                   "table_max_difference": float(np.abs(lowrank.theta(spec, finals[name])[size:] - tables).max())}
            for name in finals if name.startswith("lbfgs_random")}


def _bench_unit(cx: Context, key: str, fp: dict, compute) -> tuple[np.ndarray, dict]:
    """A benchmark run from the store if its fingerprint matches, else compute() -> (phi, record), stored."""
    hit = reuse(cx.store, key, fp, cx.log)
    if hit is not None:
        return hit
    phi, r = compute()
    r.update(key=key, device=fp["device"], fingerprint=fp, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    cx.store.put(r, phi)
    cx.log(f"bench {key} on {fp['device']}: {r['passes']:.1f} passes, {r['seconds']:.1f} s")
    return phi, r


def _device_seconds(dp, before: dict) -> dict:
    """A DevicePass's timing since the snapshot before, per pass."""
    calls = dp.timing["calls"] - before["calls"]
    return {"calls": calls, **{k: (dp.timing[k] - before[k]) / calls if calls else None for k in ("upload", "compute", "download")}}


def stage_bench(cx: Context) -> dict:
    sub, sizes = cx.sub, _sizes(cx)
    n = len(sub.base.data.train.y)
    ref, _ = subsample_lr3(cx)
    models = {}
    for model, cfg in (("M51", Config("M51", k=8)), ("M52", Config("M52", eT=-2))):
        cfg = check_config(cfg)
        spec = spec_for(sub, cfg)
        problem = train_problem(sub, spec)
        passes = {"cpu": lowrank.cpu_pass(problem, sub.base.threads)}
        if cx.gpu:
            passes["cuda"] = m5_torch.DevicePass(problem, "cuda")
        spectral = spectral_start(spec, ref)
        starts = {"spectral": spectral, **({f"random{s}": random_start(spec, ref, s) for s in RANDOM_SEEDS} if model == "M51" else {})}
        runs, finals, best = {}, {}, None
        unit = {"result": "bench", "config": config_key(cfg), "spec_sha256": spec_sha(spec), "preconditioner": spectral[1]}

        def score(phi):
            return validate(sub, spec, phi)

        def lbfgs_run(device, phi0, info, reference):
            trace = Trace(spec, passes[device], n, score, reference)
            before = dict(passes[device].timing) if device == "cuda" else None
            phi, scipy_info = q14.lbfgs(trace, phi0, lowrank.diagonal(spec, sub.base.column_counts, spectral[0]),
                                        sizes["max_passes"])
            r = {"optimizer": "lbfgs", **_run(trace, phi, scipy_info, info, n)}
            if device == "cuda":
                r.update(device_seconds_per_pass=_device_seconds(passes[device], before), device_peak_mb=passes[device].peak_mb())
            return phi, r

        def adam_run(rate, reference):
            trace = Trace(spec, passes["cpu"], n, score, reference)
            phi, info = adam(trace, sub, spec, spectral[0], rate, sizes["adam_epochs"])
            return phi, {"optimizer": "adam", **_run(trace, phi, info, spectral[1], n)}

        lbfgs = [(f"lbfgs_{name}_cpu", "cpu", name) for name in starts] + ([("lbfgs_spectral_cuda", "cuda", "spectral")] if cx.gpu else [])
        for run_name, device, name in lbfgs:
            phi0, info = starts[name]
            fp = fingerprint(sub, {**unit, "run": run_name, "optimizer": "lbfgs", "start": info, "reference": best,
                                   "max_passes": sizes["max_passes"]}, device)
            finals[run_name], runs[run_name] = _bench_unit(cx, f"bench_{config_key(cfg)}_{run_name}", fp,
                                                           lambda: lbfgs_run(device, phi0, info, best))
            best = runs[run_name]["f"] if best is None else min(best, runs[run_name]["f"])
        for rate in ADAM_RATES:
            run_name = f"adam_{rate:g}"
            fp = fingerprint(sub, {**unit, "run": run_name, "optimizer": "adam", "start": spectral[1], "reference": best,
                                   "rate": rate, "epochs": sizes["adam_epochs"], "batch": ADAM_BATCH, "decay_epochs": ADAM_DECAY,
                                   "seed": 0}, "cpu")
            finals[run_name], runs[run_name] = _bench_unit(cx, f"bench_{config_key(cfg)}_{run_name}", fp,
                                                           lambda: adam_run(rate, best))
        ref_run = min((k for k, r in runs.items() if r["optimizer"] == "lbfgs"), key=lambda k: runs[k]["f"])
        f_star, val_star = runs[ref_run]["f"], runs[ref_run]["validation"]
        for r in runs.values():
            r["to_target"] = _target(r, f_star, val_star, n)
            r["final_gap"] = (r["f"] - f_star) / n
        models[model] = {"config": config_key(cfg), "spec": spec_summary(spec), "f_star": f_star, "validation_star": val_star,
                         "reference_run": ref_run, "runs": runs, "starts": _starts(spec, runs, finals, n)}
        cx.hard.extend(check(f"bench {model} {k}: not ended by the pass cap", int(r["status"]), "not 1", ok=int(r["status"]) != 1)
                       for k, r in runs.items() if r["optimizer"] == "lbfgs")
    times: dict[str, dict] = {}
    for model, m in models.items():
        for name, r in m["runs"].items():
            family = "adam" if r["optimizer"] == "adam" else f"lbfgs_{r['device']}" if name.startswith("lbfgs_spectral") else None
            if family is None:
                continue
            t = None if r["to_target"] is None else r["to_target"]["seconds"]
            have = times.setdefault(family, {}).get(model)
            times[family][model] = t if have is None else have if t is None else min(have, t)
    per_model = {m: q14.select({f: {m: t[m]} for f, t in times.items() if m in t}) for m in models}
    return {"games": n, "games_sha": sub.games_sha, "adam": {"rates": ADAM_RATES, "epochs": sizes["adam_epochs"], "batch": ADAM_BATCH},
            "models": models, "selection": {"times": times, **q14.select(times), "per_model": per_model}}


def full_fold_lr3(cx: Context) -> tuple[Reference | None, dict]:
    """The selected full-fold LR3 of tuning.json with its provenance verified on this setup. LR fit records
    predate the games hash, so the check is by recomputation: tuning.json's manifests and training-game count
    equal this load's, and the stored theta's LR3 objective, gradient norm and validation loss on this setup's
    games equal its record. An objective summed over other games would not agree to 1e-12, so the setup's
    games_sha is given to the start only when every check passes; otherwise the Reference is None."""
    s = cx.s
    n = len(s.base.data.train.y)
    tuning = json.loads((cx.args.out / "tuning.json").read_text(encoding="utf-8"))
    key3 = tuning["finals"]["LR3"]["key"]
    lr3_store = tune.Store(cx.args.out / "fits")
    r3 = lr3_store.record(key3)
    if r3 is None:
        raise SystemExit(f"{key3} is missing from {cx.args.out / 'fits'} or its SHA-256 does not match; run scripts.q1_4.tune --tune")
    theta = lr3_store.theta(key3)
    f, g = logistic.loss_grad(tune.problem(s.base, "LR3", r3["exps"]), theta, s.base.threads)
    grad_norm, val = float(np.linalg.norm(g)), tune.validate(s.base, "LR3", theta)
    rel_f, rel_g = abs(f - r3["f"]) / abs(r3["f"]), abs(grad_norm - r3["grad_norm"]) / r3["grad_norm"]
    d_val = abs(val - r3["validation"])
    hard = [check("selected full-fold LR3 present with matching SHA-256", key3, key3),
            check("selected full-fold LR3 at the selected penalties", r3["exps"], SELECTED),
            check("tuning.json's dataset manifests equal this load's", tuning.get("sources"),
                  json.loads(json.dumps(s.base.data.sources, default=_plain))),
            check("tuning.json train games equal this setup's", tuning["train_games"], n),
            check("LR3 provenance: objective recomputed on this setup's training games against its record, relative "
                  "difference", rel_f, f"at most {LR3_F_TOLERANCE:g}", ok=rel_f <= LR3_F_TOLERANCE),
            check("LR3 provenance: gradient norm recomputed against its record, relative difference", rel_g,
                  f"at most {LR3_GRADIENT_TOLERANCE:g}", ok=rel_g <= LR3_GRADIENT_TOLERANCE),
            check("LR3 provenance: validation loss recomputed against its record", d_val,
                  f"at most {LR3_VALIDATION_TOLERANCE:g}", ok=d_val <= LR3_VALIDATION_TOLERANCE)]
    cx.hard.extend(hard)
    ok = all(h["ok"] for h in hard)
    provenance = {"key": key3, "theta_sha256": r3["theta_sha256"], "f_record": r3["f"], "f_recomputed": f, "f_relative": rel_f,
                  "grad_norm_record": r3["grad_norm"], "grad_norm_recomputed": grad_norm, "grad_norm_relative": rel_g,
                  "validation_record": r3["validation"], "validation_recomputed": val, "validation_difference": d_val,
                  "games_sha": s.games_sha if ok else None,
                  "games_sha_source": ("verified by recomputation on this setup's training games" if ok else
                                       "not verified: a provenance check failed, so no fit starts from this LR3")}
    return (Reference(theta, key3, s.games_sha) if ok else None), provenance


def stage_full_fit(cx: Context) -> dict:
    if cx.args.smoke:
        s, (ref, _) = cx.sub, subsample_lr3(cx)
        lr3 = {"key": ref.key, "games_sha": ref.games_sha,
               "games_sha_source": "smoke run: LR3 fitted on the smoke subsample; no fit runs on the full fold"}
    else:
        s = cx.s
        ref, lr3 = full_fold_lr3(cx)
        if ref is None:
            return {"lr3": lr3, "fit": None, "not_run": "the selected LR3's provenance did not verify"}
    n = len(s.base.data.train.y)
    cfg = check_config(Config("M51", k=8))
    spec = spec_for(s, cfg)
    device = m5_torch.DevicePass(train_problem(s, spec), "cuda") if cx.full_gpu else None
    phi, r = ensure(cx, s, spec, config_key(cfg), spectral_start(spec, ref), checkpoint_every=CHECKPOINT_EVERY, data_pass=device)
    if "restart" not in r:
        phi, r = confirm(s, spec, config_key(cfg), phi, r, device)
        cx.store.put(r, phi)
    cx.hard.append(check("full fit: not ended by the pass cap", int(r["status"]), "not 1", ok=int(r["status"]) != 1))
    rescore = None
    if r["device"] == "cuda":
        f_cpu = lowrank.objective(spec, lowrank.cpu_pass(train_problem(s, spec), s.base.threads), phi)[0]
        rescore = {"f_cpu": f_cpu, "f_record": r["f"], "relative": abs(f_cpu - r["f"]) / abs(f_cpu),
                   "device_peak_mb": device.peak_mb() if device is not None else None}
        cx.hard.append(check("full fit on the GPU: F rescored on the CPU, relative difference", rescore["relative"],
                             f"at most {GPU_F_TOLERANCE:g}", ok=rescore["relative"] <= GPU_F_TOLERANCE))
    if not cx.args.smoke:
        cx.hard.append(check(f"full fit: restart check moved validation loss less than {tune.RESTART_TOLERANCE:g}",
                             r["restart"]["validation_change"], f"below {tune.RESTART_TOLERANCE:g}", ok=r["restart"]["ok"]))
    per_iteration = r["seconds"] / max(r["iterations"], 1)
    scenarios = {"measured": r["iterations"], **{str(i): i for i in D_SCENARIOS}}
    return {"lr3": lr3, "games": n, "device": r["device"], "cpu_rescore": rescore,
            "fit": {**_summary(r), "resumed": r["resumed"], "restart": r["restart"],
                    "restart_rounds": len(r.get("restart_rounds", [r["restart"]]))},
            "seconds_per_iteration": per_iteration,
            "projection": {"fits": D_FITS, "hours": {name: it * per_iteration * D_FITS / 3600 for name, it in scenarios.items()},
                           "iterations": scenarios}}


RUNNERS = {"equivalence": stage_equivalence, "bench": stage_bench, "full_fit": stage_full_fit}


def c2_dir(args) -> Path:
    return args.out / ("m5_smoke" if args.smoke else "m5") / "c2"


def d_stages() -> tuple[str, ...]:
    from scripts.q1_4 import m5_d
    return m5_d.STAGES


def out_dir(args) -> Path:
    """c2/ for checkpoint C2's stages, d/ for checkpoint D's (scripts.q1_4.m5_d)."""
    from scripts.q1_4 import m5_d
    return m5_d.d_dir(args) if set(args.stages.split(",")) <= set(d_stages()) else c2_dir(args)


def preflight(args) -> dict:
    """The devices the run will use, after the checks that must pass before any data is read: a smoke run's
    subsample is at most SMOKE_GAMES, and CUDA requested but unavailable stops the run unless
    --allow-cpu-fallback is given."""
    games = args.games or (SMOKE_GAMES if args.smoke else FULL_GAMES)
    if args.smoke and games > SMOKE_GAMES:
        raise SystemExit(f"--smoke runs on at most {SMOKE_GAMES:,} games; --games {games:,} would make it a real run")
    full = args.full_fit_device or args.device
    cuda = "cuda" in (args.device, full) and m5_torch.available("cuda")
    if "cuda" in (args.device, full) and not cuda and not args.allow_cpu_fallback:
        raise SystemExit("CUDA was requested, but torch reports no CUDA device (torch missing, a CPU-only build or no "
                         "driver). Install a CUDA build of torch, ask for --device cpu, or pass --allow-cpu-fallback to "
                         "run the GPU parts on the CPU and record them as CPU runs.")
    out = {"device_requested": args.device, "device_actual": "cuda" if args.device == "cuda" and cuda else "cpu",
           "full_fit_device_requested": full, "full_fit_device_actual": "cuda" if full == "cuda" and cuda else "cpu"}
    out["cpu_fallback"] = (out["device_requested"], out["full_fit_device_requested"]) != (out["device_actual"], out["full_fit_device_actual"])
    return {**out, "subsample_games": games}


def _write(path: Path, r: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(r, indent=1, default=_plain), encoding="utf-8")
    os.replace(tmp, path)


def run(args, data: q14.Data, reference_tau2, log: tune.Log) -> dict:
    """Every requested stage in order, each recomputed from the stored units whose fingerprints match, and the
    combined record. A failed hard check stops the later stages."""
    t0 = time.time()
    pre = preflight(args)
    games = pre["subsample_games"]
    devices = {k: v for k, v in pre.items() if k != "subsample_games"}
    c2 = c2_dir(args)
    s = make_setup(data, reference_tau2, args.threads)
    wanted = [st for st in STAGES if st in args.stages.split(",")]
    stage_dir = c2 / "stages" / args.name
    stage_dir.mkdir(parents=True, exist_ok=True)
    sub = None
    if {"equivalence", "bench"} & set(wanted) or (args.smoke and "full_fit" in wanted):
        sub = subset(s, splits.subsample(data.rowid, np.ones(len(data.train.y), bool), games, SUBSAMPLE_KEYS[0]))
    cx = Context(args, log, None if args.smoke else s, sub, c2, tune.Store(c2 / "fits"), list(s.base.hard),
                 devices["device_actual"] == "cuda", devices["full_fit_device_actual"] == "cuda")
    log(f"setup: {len(data.train.y):,} training games, subsample {games:,}; stages {wanted}; devices {devices}")
    results, skipped = {}, []
    for st in wanted:
        if any(not h["ok"] for h in cx.hard):
            skipped.append(st)
            log(f"stage {st} not run: an earlier hard check failed")
            continue
        ts, before = time.time(), len(cx.hard)
        results[st] = RUNNERS[st](cx)
        results[st].update(seconds=round(time.time() - ts, 1), hard=cx.hard[before:], finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        _write(stage_dir / f"{st}.json", results[st])
        log(f"stage {st} done in {results[st]['seconds']:.0f} s")
    r = {"hard": cx.hard, "sources": data.sources, "name": args.name, "smoke": args.smoke, **devices, "threads": args.threads,
         "train_games": len(data.train.y), "validation_games": len(data.validation.y), "subsample_games": games,
         "subsample_key": hex(SUBSAMPLE_KEYS[0]), "setup": {"mu_source": s.info["mu_source"], "games_sha": s.games_sha,
                                                              "penalties": s.base.pen},
         "stages": results, "skipped_stages": skipped}
    finish(r, t0, FILES)
    if devices["device_actual"] == "cuda" or devices["full_fit_device_actual"] == "cuda":
        r["hard"] = [h for h in r["hard"] if not h["check"].startswith("peak private memory under")]
        r["hard"] += policy_checks(m5_guard.GPU_POLICY, r["run"]["memory"], WATCHDOG)
    if WATCHDOG is not None:
        r["run"]["watchdog"] = WATCHDOG.summary()
    return r


def policy_checks(policy: m5_guard.Policy, memory: dict, watchdog: m5_guard.Watchdog | None) -> list[dict]:
    """D-121's caps for a GPU process in place of the 1,500 MB private-commit rule, which WDDM's accounting makes every
    GPU process fail: peak private commit, and, as sampled by the watchdog, the peak private working set and the
    process's dedicated and shared GPU memory."""
    peak = (watchdog.peak if watchdog is not None else {})
    out = [check(f"peak private commit under {policy.private_commit_mb:,} MB ({policy.name} policy, D-121)", memory.get("peak_private_mb"),
                 f"under {policy.private_commit_mb:,}", ok=memory.get("peak_private_mb") is None or memory["peak_private_mb"] < policy.private_commit_mb)]
    for key, cap, label in (("private_working_set_mb", policy.private_ws_mb, "private working set"),
                            ("gpu_dedicated_mb", policy.gpu_dedicated_mb, "dedicated GPU memory"),
                            ("gpu_shared_mb", policy.gpu_shared_mb, "shared GPU memory")):
        if cap is not None:
            v = peak.get(key)
            out.append(check(f"peak {label} under {cap:,} MB, sampled ({policy.name} policy, D-121)", v, f"under {cap:,}",
                             ok=v is None or v < cap))
    return out


def _num(x, fmt: str = ".3g") -> str:
    return "n/a" if x is None else format(x, fmt)


def render(r: dict) -> str:
    """The markdown of m5.json."""
    lines = report.provenance(r, "Q1.4 M5 checkpoint C2: equivalence, benchmark and one full-scale fit", "python -m scripts.q1_4.m5")
    if r["smoke"]:
        lines += ["**Smoke run.** Synthetic sizes and early settings; nothing here is a result.", ""]
    lines += [f"Devices: the subsample stages asked for {r['device_requested']} and ran on {r['device_actual']}; the full fit "
              f"asked for {r['full_fit_device_requested']} and ran on {r['full_fit_device_actual']}."
              + (" **CPU fallback: a part requested on CUDA ran on the CPU.**" if r["cpu_fallback"] else ""), ""]
    if r.get("skipped_stages"):
        lines += [f"**Stopped early.** {', '.join(r['skipped_stages'])} did not run because an earlier hard check failed.", ""]
    st = r["stages"]
    if "equivalence" in st:
        e = st["equivalence"]
        lines += ["## Equivalence (H-C against H-F)", "", f"{e['games']:,} games of the nested subsample.", "",
                  table(["Fit", "Passes", "Seconds", "F per game", "Validation", "Certificate (max)", "Largest rank"],
                        [[name, _num(f["passes"], ",.0f"), _num(f["seconds"], ".1f"), _num(f["f_per_game"], ".12f"),
                          _num(f["validation"], ".10f"), _num(f["certificate_max"], ".8f"), max(f["ranks"])]
                         for name, f in (("H-C (M52, eR 0, eT -2)", e["hc"]), (f"H-F (k = {EQUIVALENCE_K})", e["hf"]))]), "",
                  f"(F_HF − F_HC) / N = {e['gap_per_game']:.2e}. H-C at τ above every singular value against LR3: relative "
                  f"difference {e['lr3_limit']['relative']:.2e}. GPU: "
                  f"{e['gpu'] if isinstance(e['gpu'], str) else 'compared at ' + str(len(e['gpu'])) + ' points'}.", ""]
        d = e.get("certificate_detail")
        if d:
            def dev(x):
                return "" if x is None else f"{x:.1e}"
            lines += ["Certificate split at H-C's rank r: on the support, max |σᵢ/γ − 1| over i ≤ r (stationarity); off it, "
                      "σ_{r+1}/γ (at most 1 at the optimum). H-F's L: its singular value r + 1, which is 0 when its rank "
                      "matches H-C's.", "",
                      table(["Group", "r", "H-C on", "H-C off", "H-F on", "H-F off", "H-F L σ_{r+1}"],
                            [[g, r, dev(d["hc"]["on_support_deviation"][g]), f"{d['hc']['off_support'][g]:.6f}",
                              dev(d["hf"]["on_support_deviation"][g]), f"{d['hf']['off_support'][g]:.6f}",
                              f"{d['hf_L_singular_values'][g][r]:.1e}"] for g, r in enumerate(d["reference_rank"])]), ""]
    if "bench" in st:
        b = st["bench"]
        rows = [[model, name, x["device"], _num(x["passes"], ",.1f"), _num(x["seconds"], ".1f"), _num(x["seconds_per_pass"], ".3f"),
                 _num(x["data_pass_seconds_per_pass"], ".3f"), _num(x["maps_seconds_per_pass"], ".3f"),
                 _num(x["games_per_second"], ",.0f"), _num(x["peak_private_mb"], ",.0f"), _num(x["final_gap"], ".2e"),
                 report.reached(x["to_target"])]
                for model, m in b["models"].items() for name, x in m["runs"].items()]
        sel = b["selection"]
        lines += ["## Optimizer benchmark", "",
                  f"{b['games']:,} games; Adam {b['adam']['epochs']} epochs of batch {b['adam']['batch']:,}.", "",
                  table(["Model", "Run", "Device", "Passes", "Seconds", "s / pass", "Pass s", "Maps s", "Games / s", "Peak MB",
                         "Final gap / N", "To target"], rows), "",
                  f"**Winner over both models: {sel['winner']}.** {sel['reason']}.", ""]
        lines += [f"- {model}: {p['winner']}. {p['reason']}." for model, p in sel.get("per_model", {}).items()] + [""]
    if "full_fit" in st:
        f = st["full_fit"]
        fit_ = f["fit"]
        prov = f["lr3"]
        lines += ["## Full-scale fit (M51, k = 8)", "", f"LR3 start `{prov['key']}`: {prov['games_sha_source']}."
                  + (f" Objective relative difference {prov['f_relative']:.1e}, gradient norm {prov['grad_norm_relative']:.1e}, "
                     f"validation {prov['validation_difference']:.1e}." if "f_relative" in prov else ""), ""]
        if fit_ is None:
            lines += [f"**Not run:** {f['not_run']}.", ""]
        else:
            lines += [f"On {f['device']}, {fit_['games']:,} games: {fit_['iterations']:,} iterations, {fit_['passes']:,.0f} passes, "
                      f"{fit_['seconds']:,.0f} s ({f['seconds_per_iteration']:.2f} s per iteration), {fit_['message']}. Restart "
                      f"check: validation moved {fit_['restart']['validation_change']:.2e} over {fit_['restart_rounds']} round(s).", "",
                      table(["Iterations per fit", "Checkpoint D, 44 fits (hours)"],
                            [[f"{name} ({f['projection']['iterations'][name]:,})", f"{h:.1f}"]
                             for name, h in f["projection"]["hours"].items()]), ""]
    return "\n".join(lines + report.run_lines(r))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="write m5.md from m5.json; reads no data")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--full-fit-device", choices=("cpu", "cuda"), help="the full fit's device, default --device")
    ap.add_argument("--allow-cpu-fallback", action="store_true",
                    help="if CUDA is requested but unavailable, run the GPU parts on the CPU instead of stopping")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--games", type=int, help=f"subsample size, default {FULL_GAMES:,} ({SMOKE_GAMES:,} with --smoke, its cap)")
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    ap.add_argument("--name", default="m5", help="stem of the run's record, log and stage folder")
    ap.add_argument("--smoke", action="store_true", help=f"every stage on at most {SMOKE_GAMES:,} games; never a result")
    ap.add_argument("--plan", type=Path, help="the execution plan (JSON) this run belongs to; required for a real run (D-122)")
    ap.add_argument("--experiment", help="the plan's experiment id this run carries out")
    ap.add_argument("--rerun", action="store_true", help="run an experiment the ledger already records as completed")
    args = ap.parse_args(argv)
    c2 = out_dir(args)
    if args.report:
        if set(args.stages.split(",")) <= set(d_stages()):
            ap.error("checkpoint D's records are rendered by python -m scripts.q1_4.m5_report")
        md = render(json.loads((c2 / f"{args.name}.json").read_text(encoding="utf-8")))
        (c2 / f"{args.name}.md").write_text(md, encoding="utf-8")
        print(f"wrote {c2 / f'{args.name}.md'}")
        return
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory hard check")
    asked = set(args.stages.split(","))
    unknown = sorted(asked - set(STAGES) - set(d_stages()))
    if unknown:
        ap.error(f"unknown stages {unknown}; this code implements {list(STAGES)} (C2) and {list(d_stages())} (D)")
    if asked & set(STAGES) and asked & set(d_stages()):
        ap.error("a run is either checkpoint C2's stages or checkpoint D's, not both")
    pre = preflight(args)
    if (args.plan is None) != (args.experiment is None):
        ap.error("--plan and --experiment go together")
    if args.plan is None and not args.smoke:
        ap.error("a real run belongs to an execution plan: pass --plan and --experiment, or run it through "
                 "python -m scripts.q1_4.m5_queue (D-122). Only --smoke runs need no plan.")
    gpu = "cuda" in (pre["device_actual"], pre["full_fit_device_actual"])
    policy = m5_guard.GPU_POLICY if gpu else m5_guard.CPU_POLICY
    log = tune.Log(c2 / "logs" / f"{args.name}.log")
    ledger, exp_id = None, args.experiment
    if args.plan is not None:
        plan = m5_guard.load_plan(args.plan)
        if plan.get("draft"):
            ap.error(f"{args.plan} is a draft plan; it runs only after its review removes \"draft\" (D-122)")
        planned_args = m5_guard.entry(plan, exp_id)["args"]
        if "--device" not in planned_args:
            ap.error(f"experiment {exp_id} in {args.plan} does not name its --device; a plan selects the hardware explicitly")
        if "--allow-cpu-fallback" in planned_args and "cuda" in planned_args:
            ap.error(f"experiment {exp_id} asks for CUDA with --allow-cpu-fallback; a plan's GPU experiment may not fall back")
        planned = ap.parse_args(planned_args)
        differ = sorted(k for k in vars(args) if k not in ("plan", "experiment", "rerun") and getattr(args, k) != getattr(planned, k))
        if differ:
            ap.error(f"the arguments differ from experiment {exp_id}'s entry in {args.plan} in {differ}")
        needed_code = set(FILES) | (set(m5_d_files()) if set(args.stages.split(",")) <= set(d_stages()) else set())
        missing = sorted(needed_code - set(plan.get("code", [])))
        if missing:
            ap.error(f"{args.plan} must list every file that computes this experiment's results under \"code\"; missing {missing}")
        def resolved(x) -> str:
            return str((m5_guard.REPO / Path(x)).resolve())
        needed_data = {resolved(x) for x in (args.root / "manifest.json", q14.SELECTION, splits_manifest())}
        missing = sorted(needed_data - {resolved(x) for x in plan.get("data", [])})
        if missing:
            ap.error(f"{args.plan} must list the dataset manifests this run reads under \"data\"; missing {missing}")
        ledger = m5_guard.Ledger(Path(plan["ledger"]))
        fps = m5_guard.plan_fingerprints(plan)
        fp = fps[exp_id]
        g = m5_guard.gate(ledger, plan, exp_id, fps, rerun=args.rerun)
        log(f"gate {exp_id}: {g.action}: {g.reason}")
        if g.action != "run":
            sys.exit(g.exit_code)
    try:
        m5_guard.preflight(policy)
    except m5_guard.ResourceError as e:
        log(e.message)
        raise
    if ledger is not None:
        ledger.begin(exp_id, fp, list(argv if argv is not None else sys.argv[1:]))
    global WATCHDOG
    WATCHDOG = m5_guard.Watchdog(policy)
    t0 = time.time()
    try:
        log(f"start: stages {args.stages}, smoke {args.smoke}, threads {args.threads}, {pre}, policy {policy.name}")
        data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
        reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
        if set(args.stages.split(",")) <= set(d_stages()):
            from scripts.q1_4 import m5_d
            r = m5_d.run(args, data, reference, log, {k: v for k, v in pre.items() if k != "subsample_games"})
        else:
            r = run(args, data, reference, log)
        r["run"]["seconds_with_load"] = round(time.time() - t0, 1)
        r["experiment"] = {"plan": str(args.plan), "id": exp_id} if ledger is not None else None
        _write(c2 / f"{args.name}.json", r)
        failed = [h["check"] for h in r["hard"] if not h["ok"]]
        code = m5_guard.EXIT_FAILED if failed else m5_guard.EXIT_OK
        log(f"wrote {c2 / f'{args.name}.json'}; hard checks failed: {failed or 'none'}. Markdown: python -m scripts.q1_4.m5 "
            f"--report --name {args.name}")
        if ledger is not None:
            ledger.finish(exp_id, "failed" if failed else "completed", code, failed,
                          extra={"record": str(c2 / f"{args.name}.json"), "device_requested": args.device,
                                 "device_actual": r.get("device_actual"), "cpu_fallback": r.get("cpu_fallback")})
    except (m5_guard.Interrupt, KeyboardInterrupt) as e:
        reason = str(e) or "Ctrl+C"
        log(f"interrupted: {reason}. Rerun the same command to resume from the last checkpoint.")
        if ledger is not None:
            ledger.finish(exp_id, "interrupted", m5_guard.EXIT_INTERRUPTED, reason=reason)
        sys.exit(m5_guard.EXIT_INTERRUPTED)
    except SystemExit as e:
        if ledger is not None:
            ledger.finish(exp_id, "crashed", m5_guard.EXIT_CRASHED, reason=f"stopped: {e.code}")
        log(f"stopped: {e.code}")
        sys.exit(e.code if isinstance(e.code, int) else m5_guard.EXIT_CRASHED)
    except Exception as e:
        where = ledger.crash_log(exp_id) if ledger is not None else None
        log(f"crashed: {type(e).__name__}: {e}" + (f"; traceback in {where}" if where else ""))
        if ledger is not None:
            ledger.finish(exp_id, "crashed", m5_guard.EXIT_CRASHED, reason=f"{type(e).__name__}: {e}", extra={"failure_log": str(where)})
        import traceback
        traceback.print_exc()
        sys.exit(m5_guard.EXIT_CRASHED)
    finally:
        WATCHDOG = None
    sys.exit(code)


def splits_manifest() -> Path:
    return Path("outputs/q1_3/splits.json")


def m5_d_files() -> tuple[str, ...]:
    from scripts.q1_4 import m5_d
    return m5_d.FILES


if __name__ == "__main__":
    # python -m loads this file as __main__, and m5_d imports it again as scripts.q1_4.m5. Run that copy, so the
    # WATCHDOG main() sets is the one m5_d's fits poll.
    import importlib
    importlib.import_module("scripts.q1_4.m5").main()
