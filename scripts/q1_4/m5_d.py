"""Checkpoint D of M5: the tuning, seed, half-fold and residual-penalty procedures of M5.1, M5.2 (H-C) and M5.2F (H-F)
at full scale and in the 500k pilot (docs/research/Q1.4_M5.md §4.8, §5.4, §5.7, §7.3, §7.4, §7.7, C21.7 and C21.8;
D-094, D-111, D-117, D-123, D-124). scripts.q1_4.m5 runs these as stages; the evaluation is scripts.q1_4.m5_eval and
M5.3 is scripts.q1_4.m5_m53.

A scope is one set of training games with its own setup, LR3 reference and fit store: "full" (the training fold; in a
smoke run the SMOKE_GAMES subsample), "pilot" (PILOT_GAMES of the nested subsample on SUBSAMPLE_KEYS[0]; SMOKE_GAMES // 2
in a smoke run) and the halves of either by HALF_KEY. Every count, penalty, seen set, start and selection of a scope comes
from its own games (§7.7 rules 1 to 4); the pilot's LR3 is tuned by Q1.4's procedure on the pilot's games, so no
full-scale coefficient, start, penalty or validation-selected configuration enters it.

A Study is one scope's procedures as a replay over its fit store (D-069): each step asks for the fits it needs, which
are reused when stored under an equal fingerprint (scripts.q1_4.m5.fit) and computed otherwise, so a later experiment
rebuilds an earlier one's selections from the stored fits instead of reading its records, a rerun after a stop repeats
only the unit in progress, and a replay takes the same decisions. With compute False (the evaluation and M5.3) a missing
fit is an error, and a stored fit is accepted when its code, data, games and spec match, whatever device made it.

Each family's first tuning fit runs to the tight stop with D-123's probe; OD-18's early stop is adopted for the family's
other tuning fits only if the probe passes D-064's test, and decisions within max(1e-6, 10 x the probe's validation gap)
are taken on tight fits. Refinements are adopted at a gain of at least REFINE_THRESHOLD (§7.3).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_torch, svd, tune
from src import logistic, lowrank, splits
from src.logistic import GROUPS
from src.splits import SUBSAMPLE_KEYS

PILOT_GAMES = 500_000
HALF_KEY = svd.HALF_KEYS[0]
EARLY_RULE = tune.RULES[0]
M51_EF = 3
M51_EF_GRID = (1, 3, 5)
M51_PROBE_K = 8
EF_STEP, ES_STEP = 2, 2
HC_ER = (0, -1, 1)
HF_ER = (0, -1, 1, 2)
SEED_F_GAP, SEED_VALIDATION_GAP = 1e-8, 1e-6
HM6_SUPPORT, HM6_REFUTE = 1e-6, 1e-5
PARSIMONY = 1e-5
MU_RULE = 0.05
NESTING_TOLERANCE = 1e-12
LINEAGE = {"M51": "spectral", "M52": "path", "M52F": "from_m51"}
FILES = ("scripts/q1_4/m5_d.py", "scripts/q1_4/m5_eval.py", "scripts/q1_4/m5_m53.py", "scripts/q1_4/m5_residuals.py",
         "scripts/q1_4/svd.py", "scripts/q1_4/evaluate.py", "scripts/q1_4/m5_pilot.py", "scripts/q1_3/benchmark.py",
         "src/evaluation.py")


class Missing(Exception):
    """A fit a replay needs is not stored, and the study may not compute it."""


class Scope(NamedTuple):
    """One set of training games: its name, setup, LR3 reference (spectral starts, H-C's path), fit store, the scale of
    its tau grid, and where its LR3 came from."""
    name: str
    s: m5.Setup
    ref: m5.Reference
    store: tune.Store
    scale: str
    lr3: dict


class Family(NamedTuple):
    """A model family as the tuner sees it: its name, the lineage label its fits are stored under, its starts, its
    tuning rule (None: tight) and the probe's validation gap that sets the decision margin."""
    name: str
    lineage: str
    start: Callable
    rule: float | None
    error: float


def _finite(o):
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_finite(v) for v in o]
    return None if isinstance(o, float) and not math.isfinite(o) else o


def _plain(o):
    """JSON-plain, with NaN and infinities as null so records are strict JSON."""
    return _finite(json.loads(json.dumps(o, default=m5._plain)))


def family_flags(flags: list, label: str) -> list:
    return [f for f in flags if f.split()[0].rstrip(":") == label]


def fit_summary(r: dict) -> dict:
    """The parts of a fit record a stage keeps: identity, effort, objective, validation, ranks and the compact trace."""
    keep = ("key", "config", "mode", "device", "games", "message", "status", "iterations", "passes", "seconds",
            "seconds_per_pass", "data_pass_seconds_per_pass", "f", "f_per_game", "grad_norm", "validation", "resumed")
    out = {k: r.get(k) for k in keep}
    d = r.get("diagnostics") or {}
    out.update(start=(r.get("start_info") or {}).get("kind"), ranks=d.get("ranks"),
               certificate_max=max(d["certificate"]) if d.get("certificate") else None,
               balance_max=max(d["balance"]) if d.get("balance") else None, trace=r.get("trace"))
    for k in ("early_stop_probe", "restart", "early_validation", "early_error"):
        if k in r:
            out[k] = r[k]
    if "restart_rounds" in r:
        out["restart_rounds"] = len(r["restart_rounds"])
    return out


# Scopes.

def lr3_fit(cx, s: m5.Setup, exps: dict, store: tune.Store, label: str) -> tuple[m5.Reference, dict]:
    """LR3 at exps on s's games, tight from their counting solution with the restart protocol, stored with a fingerprint."""
    key = f"lr3_{label}_" + tune.key("LR3", exps, "tight")
    fp = m5.fingerprint(s, {"result": "lr3", "exps": exps, "start": "counting solution of these games"}, "cpu")
    hit = m5.reuse(store, key, fp, cx.log)
    if hit is None:
        theta, r = tune.fit(s.base, "LR3", exps, tune.counting_start(s.base, "LR3"), None, "counting solution of these games")
        rounds = []
        for _ in range(tune.RESTART_ROUNDS):
            chk, theta2 = tune.restart(s.base, "LR3", exps, theta, r["f"], r["validation"])
            rounds.append({k: v for k, v in chk.items() if k != "trace"})
            if chk["ok"]:
                break
            theta, r["f"], r["validation"] = theta2, chk["f_after"], chk["validation_after"]
        r.update(key=key, games=len(s.base.data.train.y), games_sha=s.games_sha, device="cpu", fingerprint=fp, restart=rounds,
                 finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        store.put(r, theta)
        cx.log(f"LR3 {key}: {r['passes']:.0f} passes, {r['seconds']:.1f} s, restart ok {[x['ok'] for x in rounds]}")
        hit = theta, r
    return m5.Reference(hit[0], key, s.games_sha), hit[1]


def lr_rule(cx) -> tuple[float | None, float]:
    """Q1.4's adopted early-stop rule and checkpoint B's observed validation error (tune.tune), for LR3's tuning in the
    pilot; a smoke run without full_run.json uses the rule with no observed error."""
    path = cx.args.out / "full_run.json"
    if not path.exists():
        if cx.args.smoke:
            return EARLY_RULE, 0.0
        raise SystemExit(f"{path} is missing; LR3's tuning in the pilot uses Q1.4's adopted early-stop rule from it")
    full = json.loads(path.read_text(encoding="utf-8"))
    rule = full["adopted_rule"]
    return rule, (full["rules"][f"{rule:g}"]["validation_gap"] if rule is not None else 0.0)


def tuned_lr3(cx, s: m5.Setup, root: Path) -> tuple[m5.Reference, dict]:
    """LR3 tuned on s's games by Q1.4's procedure (§5.3, D-069; tune.tune): LR1's kappa_S, LR3's interaction grid and
    kappa_S, the per-class refinement and the final fit with the restart protocol. The LR store carries no fingerprints,
    so its folder is named by the games and the LR code, and a change of either starts a new one."""
    lr_code = m5.code_sha(tune.FILES)
    store = tune.Store(root / f"lr_{s.games_sha[:12]}_{lr_code[:12]}")
    rule, error = lr_rule(cx)
    tu = tune.Tuner(s.base, store, cx.log, rule, error)
    lr1 = tu.lr1()
    before = tu.interaction("LR3", lr1["S"])
    exps = tu.refine_lr3(before)
    final = tu.final("LR3", exps)
    runs = [r for m, cfgs in tu.done.items() for e in cfgs for mode in ("early", "tight")
            if (r := store.record(tune.key(m, e, mode))) is not None]
    cx.hard.append(check(f"pilot LR3 {final['key']}: restart check passed", bool(final["restart"]["ok"]), True))
    cx.hard.append(check(f"pilot LR3 {final['key']}: not ended by the pass cap", int(final["status"]), "not 1",
                         ok=int(final["status"]) != 1))
    info = {"key": final["key"], "exps": exps, "lr1": lr1, "before_refinement": before, "store": str(store.root),
            "rule": rule, "rule_error": error, "margin": tu.margin(), "steps": tu.steps, "flags": tu.flags,
            "configurations": {m: len(v) for m, v in tu.done.items()}, "validation": final["validation"],
            "f_per_game": final["f_per_game"], "restart": final["restart"], "games": len(s.base.data.train.y),
            "compute": {"fits": len(runs), "passes": float(sum(r["passes"] for r in runs)), "seconds": float(sum(r["seconds"] for r in runs)),
                        "device": "cpu"}}
    return m5.Reference(store.theta(final["key"]), final["key"], s.games_sha), info


def full_scope(cx) -> Scope:
    """The training fold with the selected LR3 of tuning.json verified by recomputation (m5.full_fold_lr3); in a smoke
    run the SMOKE_GAMES subsample with LR3 at the selected penalties fitted on it."""
    if cx.args.smoke:
        s = m5.subset(cx.s, splits.subsample(cx.data.rowid, np.ones(len(cx.data.train.y), bool), m5.SMOKE_GAMES, SUBSAMPLE_KEYS[0]))
        store = tune.Store(cx.root / "fits" / "full")
        ref, r = lr3_fit(cx, s, m5.SELECTED, store, "smoke")
        return Scope("full", s, ref, store, "full", {"key": ref.key, "exps": m5.SELECTED, "source": "smoke: fitted on the subsample"})
    ref, prov = m5.full_fold_lr3(cx)
    if ref is None:
        raise SystemExit("the selected full-fold LR3's provenance did not verify; no checkpoint D fit starts from it")
    return Scope("full", cx.s, ref, tune.Store(cx.root / "fits" / "full"), "full", {**prov, "exps": m5.SELECTED})


def pilot_scope(cx) -> Scope:
    """PILOT_GAMES of the nested subsample on SUBSAMPLE_KEYS[0] (§7.7), with LR3 tuned on them."""
    games = m5.SMOKE_GAMES // 2 if cx.args.smoke else PILOT_GAMES
    s = m5.subset(cx.s, splits.subsample(cx.data.rowid, np.ones(len(cx.data.train.y), bool), games, SUBSAMPLE_KEYS[0]))
    ref, info = tuned_lr3(cx, s, cx.root / "fits")
    return Scope("pilot", s, ref, tune.Store(cx.root / "fits" / "pilot"), "pilot", info)


def half_mask(rowid: np.ndarray, side: str) -> np.ndarray:
    u = splits.unit(rowid, HALF_KEY)
    return (u < 0.5) if side == "A" else (u >= 0.5)


def half_scope(cx, parent: Scope, side: str) -> Scope:
    """Half side of parent's games by HALF_KEY, with its own counts, penalties and seen sets (m5.subset). The full
    fold's halves are M5.0's (svd.half_setup), whose LR3 fits are reused after recomputation of their objective and
    validation loss at the full-fold penalties they were fitted with, and refitted the same way if that fails; other
    halves fit LR3 at their parent's LR3 exponents on their own games."""
    s = m5.subset(parent.s, half_mask(parent.s.base.data.rowid, side))
    store = tune.Store(cx.root / "fits" / f"{parent.name}_{side}")
    exps = parent.lr3.get("exps", m5.SELECTED)
    if parent.name == "full" and not cx.args.smoke:
        ref, info = m50_half_lr3(cx, parent, s, side, store)
    else:
        ref, r = lr3_fit(cx, s, exps, store, f"{parent.name}_{side}")
        info = {"key": ref.key, "exps": exps, "source": "fitted on this half at its own penalties", "validation": r["validation"],
                "compute": {"fits": 1, "passes": r.get("passes"), "seconds": r.get("seconds"), "device": "cpu"}}
    return Scope(f"{parent.name}_{side}", s, ref, store, parent.scale, {**info, "exps": exps})


def m50_half_lr3(cx, parent: Scope, s: m5.Setup, side: str, store: tune.Store) -> tuple[m5.Reference, dict]:
    key = svd.half_key(HALF_KEY, side)
    m50 = tune.Store(cx.args.out / "m5" / "fits")
    r = m50.record(key)
    base = s.base._replace(pen=parent.s.base.pen)
    info = {"key": key, "source": "M5.0's half-fold LR3 (svd.half_setup), at the full-fold penalties"}
    if r is not None and r.get("games") == len(s.base.data.train.y):
        theta = m50.theta(key)
        f = logistic.loss_grad(tune.problem(base, "LR3", m5.SELECTED), theta, s.base.threads)[0]
        val = tune.validate(base, "LR3", theta)
        rel, dv = abs(f - r["f"]) / abs(r["f"]), abs(val - r["validation"])
        info.update(f_relative=rel, validation_difference=dv)
        if rel <= m5.LR3_F_TOLERANCE and dv <= m5.LR3_VALIDATION_TOLERANCE:
            info["verified"] = True
            return m5.Reference(theta, key, s.games_sha), info
    info.update(verified=False, source="refitted as svd.half_setup did: M5.0's record was missing or did not recompute")
    cx.log(f"{key}: not reused ({info}); refitting on this half at the full-fold penalties")
    ref, _ = lr3_fit(cx, s._replace(base=base), m5.SELECTED, store, f"m50_{side}")
    return m5.Reference(ref.theta, ref.key, s.games_sha), {**info, "key": ref.key}


# The study.

class Study:
    """One scope's procedures as a replay over its fit store; see the module docstring."""

    def __init__(self, cx, sc: Scope, gpu: bool, compute: bool = True):
        self.cx, self.sc, self.gpu, self.compute = cx, sc, gpu, compute
        self.steps, self.flags, self.touched = [], [], {}
        self.done: dict[str, list] = {}
        self._device, self._families, self._cache, self._records = None, {}, {}, {}
        self._code = m5.code_sha()
        self._data = hashlib.sha256(json.dumps(sc.s.base.data.sources, sort_keys=True, default=str).encode()).hexdigest()

    @contextlib.contextmanager
    def replaying(self):
        """Within it the study only replays: a fit that an earlier experiment stored is read, and one it should have
        stored and did not is an error (Missing, the run crashes with exit 5), never a silent refit. Each stage replays
        the steps of the experiments before it this way and computes only its own."""
        before = self.compute
        self.compute = False
        try:
            yield
        finally:
            self.compute = before

    # Passes and devices.

    def device(self) -> str:
        return "cuda" if self.gpu else "cpu"

    def data_pass(self, spec: lowrank.Spec):
        problem = m5.train_problem(self.sc.s, spec)
        if not self.gpu:
            return lowrank.cpu_pass(problem, self.sc.s.base.threads)
        if self._device is None:
            self._device = m5_torch.DevicePass(problem, "cuda")
        return self._device.with_penalty(problem.penalty)

    def release(self) -> None:
        """Frees this scope's games on the device before another scope's go there."""
        if self._device is not None:
            torch = self._device.torch
            self._device = None
            torch.cuda.empty_cache()

    # Fits.

    def spec(self, cfg: m5.Config) -> lowrank.Spec:
        return m5.spec_for(self.sc.s, cfg)

    def check(self, cfg: m5.Config, beyond_grid: bool) -> m5.Config:
        return m5.check_config(cfg, self.sc.scale, beyond_grid)

    def lineage(self, name: str) -> str:
        return LINEAGE[name]

    def key(self, cfg: m5.Config, lineage: str, rule) -> str:
        return m5.fit_key(m5.config_key(cfg), lineage, rule)

    def valid(self, r: dict | None, spec: lowrank.Spec) -> bool:
        """Whether a stored record belongs to this scope's games and data, the current code and this spec; while
        computing, also this run's device and threads, as m5.fit's fingerprint asks."""
        if r is None:
            return False
        fp = r.get("fingerprint") or {}
        ok = (fp.get("games_sha") == self.sc.s.games_sha and fp.get("code_sha256") == self._code
              and fp.get("spec_sha256") == m5.spec_sha(spec) and fp.get("data_sha256") == self._data)
        if ok and self.compute:
            ok = fp.get("device") == self.device() and fp.get("threads") == self.sc.s.base.threads
        return ok

    def stored_record(self, cfg: m5.Config, lineage: str, rule) -> dict | None:
        """The valid stored record of cfg in this lineage and mode, cached; decisions read only records, so a replay over
        dozens of fits holds no parameter vectors."""
        key = self.key(cfg, lineage, rule)
        if key not in self._records:
            r = self.sc.store.record(key)
            self._records[key] = r if self.valid(r, self.spec(cfg)) else None
        return self._records[key]

    def stored(self, cfg: m5.Config, lineage: str, rule) -> tuple[np.ndarray, dict] | None:
        """The valid stored fit with its parameters, read from the store each time."""
        r = self.stored_record(cfg, lineage, rule)
        return None if r is None else (self.sc.store.theta(r["key"]), r)

    def fit(self, cfg: m5.Config, lineage: str, start: Callable, rule, probe=None, beyond_grid: bool = False,
            phi_ref=None) -> tuple[np.ndarray, dict]:
        """The fit of cfg in this lineage and mode: stored, or computed from start() (a thunk, so a replay computes
        no start) unless this study only replays."""
        self.check(cfg, beyond_grid)
        key = self.key(cfg, lineage, rule)
        if not self.compute:
            hit = self.stored(cfg, lineage, rule)
            if hit is None:
                raise Missing(f"{self.sc.name}: {key} is not stored under the current code and data")
            self.touched[key] = hit[1]
            return hit
        spec = self.spec(cfg)
        phi0, info = start()
        if info["kind"] != lineage:
            info = {**info, "kind": lineage}
        phi, r = m5.fit(self.sc.s, spec, m5.config_key(cfg), phi0, info, rule=rule, data_pass=self.data_pass(spec),
                        store=self.sc.store, checkpoint_every=m5.CHECKPOINT_EVERY, log=self.cx.log, probe=probe, phi_ref=phi_ref)
        self.cx.log(f"[{self.sc.name}] fit {r['key']} on {r['device']}: {r['iterations']} iterations, {r['seconds']:.1f} s, "
                    f"F/N {r['f_per_game']:.10f}, validation {r['validation']:.10f}")
        self._records[key] = r
        self.touched[key] = r
        return phi, r

    def note(self, fam: Family, cfg: m5.Config) -> None:
        if cfg not in self.done.setdefault(fam.name, []):
            self.done[fam.name].append(cfg)

    def tight(self, fam: Family, cfg: m5.Config, beyond_grid: bool = False) -> tuple[np.ndarray, dict]:
        """cfg at the tight stop: a stored tight fit of its lineage, else its tuning fit run on to the tight stop,
        recording the early fit's validation error there (D-064)."""
        hit = self.stored(cfg, fam.lineage, None)
        if hit is not None:
            self.touched[hit[1]["key"]] = hit[1]
            self.note(fam, cfg)
            return hit
        if fam.rule is None:
            out = self.fit(cfg, fam.lineage, fam.start(cfg), None, beyond_grid=beyond_grid)
            self.note(fam, cfg)
            return out
        phi_e, early = self.ensure(fam, cfg, beyond_grid)
        cont = {**early["start_info"], "kind": fam.lineage, "continued_from": early["key"],
                "theta_sha256": m5.vector_sha(phi_e)}
        phi, r = self.fit(cfg, fam.lineage, lambda: (phi_e, cont), None, beyond_grid=beyond_grid)
        if "early_error" not in r:
            r = {**r, "early_validation": early["validation"], "early_error": abs(early["validation"] - r["validation"])}
            if self.compute:
                self.sc.store.put(r, phi)
            self._records[r["key"]] = r
        return phi, r

    def ensure(self, fam: Family, cfg: m5.Config, beyond_grid: bool = False) -> tuple[np.ndarray, dict]:
        """The tuning fit of cfg: its tight fit if stored, else its early fit (tight when the family's rule is None)."""
        hit = self.stored(cfg, fam.lineage, None)
        if hit is None:
            hit = self.fit(cfg, fam.lineage, fam.start(cfg), fam.rule, beyond_grid=beyond_grid)
        self.touched[hit[1]["key"]] = hit[1]
        self.note(fam, cfg)
        return hit

    def record(self, fam: Family, cfg: m5.Config) -> dict:
        r = self.stored_record(cfg, fam.lineage, None) or (self.stored_record(cfg, fam.lineage, fam.rule) if fam.rule is not None else None)
        if r is None:
            raise Missing(f"{self.sc.name}: no fit of {m5.config_key(cfg)}")
        return r

    def value(self, fam: Family, cfg: m5.Config) -> float:
        return self.record(fam, cfg)["validation"]

    def is_tight(self, fam: Family, cfg: m5.Config) -> bool:
        return self.stored_record(cfg, fam.lineage, None) is not None

    def margin(self, fam: Family) -> float:
        return max(tune.MARGIN_FLOOR, 10 * fam.error)

    def decide(self, fam: Family, cands: list, why: str) -> m5.Config:
        """The candidate with the lowest validation loss, candidates within the margin of it taken on tight fits."""
        while True:
            vals = [self.value(fam, c) for c in cands]
            b, m = int(np.argmin(vals)), self.margin(fam)
            close = [c for c, v in zip(cands, vals) if v - vals[b] < m]
            loose = [c for c in close if not self.is_tight(fam, c)]
            if len(close) < 2 or not loose:
                break
            for c in loose:
                self.tight(fam, c, beyond_grid=True)
        self.steps.append({"family": fam.name, "step": why, "candidates": [m5.config_key(c) for c in cands], "validation": vals,
                           "tight": [self.is_tight(fam, c) for c in cands], "margin": m, "chosen": m5.config_key(cands[b])})
        self.cx.log(f"[{self.sc.name}] decide {why}: {m5.config_key(cands[b])} (margin {m:.1e})")
        return cands[b]

    def adopt(self, fam: Family, base: m5.Config, cand: m5.Config, why: str, threshold: float = tune.REFINE_THRESHOLD) -> bool:
        """Whether cand lowers base's validation loss by at least threshold, near-threshold comparisons on tight fits."""
        while True:
            gain, m = self.value(fam, base) - self.value(fam, cand), self.margin(fam)
            loose = [c for c in (base, cand) if not self.is_tight(fam, c)]
            if abs(gain - threshold) >= m or not loose:
                break
            for c in loose:
                self.tight(fam, c, beyond_grid=True)
        ok = bool(gain >= threshold)
        self.steps.append({"family": fam.name, "step": why, "base": m5.config_key(base), "candidate": m5.config_key(cand),
                           "gain": gain, "threshold": threshold, "margin": m, "adopted": ok})
        self.cx.log(f"[{self.sc.name}] adopt {why}: {m5.config_key(cand)} gains {gain:.2e}, adopted {ok}")
        return ok

    def grid(self, fam: Family, base: m5.Config, field: str, points, step, why: str, beyond=False) -> m5.Config:
        """Points of field in order, then D-069's edge rule: while the best is at an edge of what was tried, one more
        step past it, at most tune.MAX_EXTENSIONS times and within m5.EXPONENT_RANGE."""
        tried = []
        for e in points:
            self.ensure(fam, base._replace(**{field: e}), beyond)
            tried.append(e)
        for extension in range(tune.MAX_EXTENSIONS + 1):
            be = getattr(self.decide(fam, [base._replace(**{field: e}) for e in tried], f"{why}: grid"), field)
            edge = be + step if be == max(tried) else be - step if be == min(tried) else None
            if edge is None or abs(edge) > m5.EXPONENT_RANGE:
                break
            if extension == tune.MAX_EXTENSIONS:
                self.flags.append(f"{why}: best value 2**{be} still at the edge after {tune.MAX_EXTENSIONS} extensions")
                break
            self.ensure(fam, base._replace(**{field: edge}), True)
            tried.append(edge)
        return base._replace(**{field: be})

    def final(self, fam: Family, cfg: m5.Config, lineage: str | None = None, start: Callable | None = None) -> tuple[np.ndarray, dict]:
        """cfg at the tight stop with D-069's restart protocol (m5.confirm), stored with its rounds. lineage and start
        give a seed run (random starts); by default the family's own lineage."""
        lineage = lineage or fam.lineage
        if lineage == fam.lineage:
            phi, r = self.tight(fam, cfg, beyond_grid=True)
        else:
            phi, r = self.fit(cfg, lineage, start, None, beyond_grid=True)
        if "restart" not in r:
            if not self.compute:
                raise Missing(f"{self.sc.name}: restart check of {r['key']}")
            spec = self.spec(cfg)
            phi, r = m5.confirm(self.sc.s, spec, m5.config_key(cfg), phi, r, self.data_pass(spec))
            r["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self.sc.store.put(r, phi)
            self.cx.log(f"[{self.sc.name}] restart check of {r['key']}: validation moved {r['restart']['validation_change']:.2e} "
                        f"over {len(r['restart_rounds'])} round(s), ok {r['restart']['ok']}")
        self._records[r["key"]] = r
        self.touched[r["key"]] = r
        return phi, r

    # D-123's probe.

    def family(self, name: str, probe_cfg: m5.Config, start: Callable) -> Family:
        """name's tuning family on this scope: its probe fit (tight, probed) decides whether its other tuning fits stop
        early. The probe fit is also its configuration's tight fit."""
        if name in self._families:
            return self._families[name]
        draft = Family(name, self.lineage(name), start, None, 0.0)
        _, r = self.fit(probe_cfg, draft.lineage, start(probe_cfg), None, probe=EARLY_RULE)
        p = r.get("early_stop_probe")
        if p is None:
            raise Missing(f"{self.sc.name}: the tight fit of {m5.config_key(probe_cfg)} carries no early-stop probe")
        fam = draft._replace(rule=EARLY_RULE if p["passed"] else None, error=p["validation_gap"])
        self.note(fam, probe_cfg)
        self._families[name] = fam
        self.cx.log(f"[{self.sc.name}] {name}: early-stop probe on {m5.config_key(probe_cfg)} "
                    f"{'passed' if p['passed'] else 'failed'} (F gap {p['f_gap_per_game']:.1e}, validation gap "
                    f"{p['validation_gap']:.1e}); tuning fits {'early' if p['passed'] else 'tight'}")
        return fam

    def probe_summary(self, fam: Family, probe_cfg: m5.Config) -> dict:
        r = self.record(fam, probe_cfg)
        return {"config": m5.config_key(probe_cfg), **r["early_stop_probe"], "adopted_rule": fam.rule, "margin": self.margin(fam)}

    # Seeds (§4.8).

    def seeds(self, fam: Family, cfg: m5.Config, base_start: str, random: Callable) -> dict:
        """cfg from the family's start and from three random starts, each to the tight stop with the restart protocol.
        Agreement within SEED_F_GAP per game and SEED_VALIDATION_GAP means negligible optimization noise; the selected
        start is the lowest training objective, never the best validation loss."""
        runs = {base_start: self.final(fam, cfg)}
        for seed in m5.RANDOM_SEEDS:
            runs[f"random{seed}"] = self.final(fam, cfg, f"random{seed}", random(cfg, seed))
        n = len(self.sc.s.base.data.train.y)
        f = {k: r["f"] for k, (_, r) in runs.items()}
        v = {k: r["validation"] for k, (_, r) in runs.items()}
        chosen = min(f, key=f.get)
        spread_f, spread_v = (max(f.values()) - min(f.values())) / n, max(v.values()) - min(v.values())
        size = self.spec(cfg).layout.strength_size
        tables = {k: lowrank.theta(self.spec(cfg), phi)[size:] for k, (phi, _) in runs.items()}
        return {"config": m5.config_key(cfg), "runs": {k: fit_summary(r) for k, (_, r) in runs.items()},
                "f_spread_per_game": spread_f, "validation_spread": spread_v,
                "negligible": bool(spread_f <= SEED_F_GAP and spread_v <= SEED_VALIDATION_GAP), "chosen": chosen,
                "table_max_difference": {k: float(np.abs(t - tables[chosen]).max()) for k, t in tables.items()},
                "_chosen": runs[chosen]}

    # CPU verification of GPU fits, and D-119's certificate.

    def verify(self, cfg: m5.Config, phi: np.ndarray, r: dict, name: str, certify: bool, allow_cap: bool,
               hard: bool = True) -> dict:
        """A final fit's checks: not ended by the pass cap, the restart check, the CPU rescoring of a GPU fit (F within
        m5.GPU_F_TOLERANCE, and D-120's comparison at the final point), and with certify D-119's certificate (allow_cap:
        groups at their rank cap are reported, not failed). hard puts them among the run's hard checks; otherwise they
        are recorded only (seed runs other than the selected one)."""
        spec = self.spec(cfg)
        checks = [check(f"{name}: not ended by the pass cap", int(r["status"]), "not 1", ok=int(r["status"]) != 1),
                  check(f"{name}: restart check moved validation loss less than {tune.RESTART_TOLERANCE:g}",
                        r["restart"]["validation_change"], f"below {tune.RESTART_TOLERANCE:g}", ok=bool(r["restart"]["ok"]))]
        out = {}
        if r["device"] == "cuda":
            problem = m5.train_problem(self.sc.s, spec)
            f_cpu = lowrank.objective(spec, lowrank.cpu_pass(problem, self.sc.s.base.threads), phi)[0]
            rel = abs(f_cpu - r["f"]) / abs(f_cpu)
            created = self._device is None
            if created:
                self._device = m5_torch.DevicePass(problem, "cuda")
            cmp = m5.gpu_compare(problem, {"final": lowrank.theta(spec, phi)}, self.sc.s.base.threads, gpu=self._device)
            out["cpu_rescore"] = {"f_cpu": f_cpu, "f_gpu": r["f"], "relative": rel, "gpu_compare": cmp}
            checks.append(check(f"{name}: GPU fit's F rescored on the CPU, relative difference", rel, f"at most {m5.GPU_F_TOLERANCE:g}",
                                ok=rel <= m5.GPU_F_TOLERANCE))
            checks += [{**c, "check": f"{name}: {c['check']}"} for c in m5.gpu_checks(cmp)]
            if created or certify:
                # The certificate runs on the CPU. Windows charges GPU memory, torch's cache included, to the process's commit.
                self.release()
        if certify:
            cert = lowrank.certify(spec, phi, m5.train_problem(self.sc.s, spec), self.sc.s.base.threads, poll=m5._poll)
            out["certify"] = m5.certificate_summary(cert)
            checks += m5.certificate_checks(name, cert, allow_cap=allow_cap)
            out["cap_binds"] = cert["off_support"]["cap_binds"]
        out["checks"] = checks
        if hard:
            self.cx.hard.extend(checks)
        return _plain(out)

    # M5.1.

    def m51_start(self, cfg: m5.Config) -> Callable:
        return lambda: m5.spectral_start(self.spec(cfg), self.sc.ref)

    def m51_random(self, cfg: m5.Config, seed: int) -> Callable:
        return lambda: m5.random_start(self.spec(cfg), self.sc.ref, seed)

    def m51_family(self) -> Family:
        return self.family("M51", m5.Config("M51", k=M51_PROBE_K, eF=M51_EF), self.m51_start)

    def m51_sweep(self) -> dict:
        """k in m5.KS at kappa_F = 8 (D-117), spectral starts (§4.8)."""
        fam = self.m51_family()
        return {k: self.ensure(fam, m5.Config("M51", k=k, eF=M51_EF))[1] for k in m5.KS}

    def m51_select(self) -> m5.Config:
        """§7.3 with D-117: the two best k, kappa_F in {2, 8, 32} at each with the edge rule, the better of the two, kappa_F
        x1/2 and x2 and then kappa_S x1/4 and x4 adopted at a gain of REFINE_THRESHOLD, and §3.6's parsimony rule."""
        if "m51" in self._cache:
            return self._cache["m51"]
        fam = self.m51_family()
        self.m51_sweep()
        cands = [m5.Config("M51", k=k, eF=M51_EF) for k in m5.KS]
        best = self.decide(fam, cands, "M5.1 k: best")
        second = self.decide(fam, [c for c in cands if c != best], "M5.1 k: second best")
        at_k = [self.grid(fam, c, "eF", M51_EF_GRID, EF_STEP, f"M5.1 kappa_F at k = {c.k}") for c in (best, second)]
        top = self.decide(fam, at_k, "M5.1: the better of the two k")
        for field, step, why in (("eF", 1, "kappa_F x2 or x1/2"), ("eS", ES_STEP, "kappa_S x4 or x1/4")):
            up, down = top._replace(**{field: getattr(top, field) + step}), top._replace(**{field: getattr(top, field) - step})
            for c in (up, down):
                self.ensure(fam, c, True)
            cand = self.decide(fam, [up, down], f"M5.1 {why}")
            if self.adopt(fam, top, cand, f"M5.1 {why}"):
                top = cand
        chosen = self.parsimony(fam, top)
        self._cache["m51"] = chosen
        return chosen

    def parsimony(self, fam: Family, top: m5.Config) -> m5.Config:
        """§3.6: the smallest k whose best fitted validation loss is within PARSIMONY of the best, at that k's best fitted
        configuration; comparisons near the threshold on tight fits (D-064)."""
        while True:
            by_k = {}
            for c in self.done["M51"]:
                v = self.value(fam, c)
                if c.k not in by_k or v < by_k[c.k][1]:
                    by_k[c.k] = (c, v)
            v_best = min(v for _, v in by_k.values())
            m = self.margin(fam)
            best_cfg = min(by_k.values(), key=lambda cv: cv[1])[0]
            near = [c for c, v in by_k.values() if abs(v - v_best - PARSIMONY) < m]
            loose = [c for c in set(near) | ({best_cfg} if near else set()) if not self.is_tight(fam, c)]
            if not loose:
                break
            for c in loose:
                self.tight(fam, c, beyond_grid=True)
        k = min(k for k, (_, v) in by_k.items() if v - v_best < PARSIMONY)
        chosen = by_k[k][0]
        self.steps.append({"family": "M51", "step": "parsimony (§3.6)", "best": m5.config_key(min(by_k.values(), key=lambda cv: cv[1])[0]),
                           "best_validation": v_best, "by_k": {str(kk): [m5.config_key(c), v] for kk, (c, v) in sorted(by_k.items())},
                           "threshold": PARSIMONY, "margin": m, "chosen": m5.config_key(chosen), "refined": m5.config_key(top)})
        return chosen

    def m51_seeds(self) -> dict:
        if "m51_seeds" in self._cache:
            return self._cache["m51_seeds"]
        fam = self.m51_family()
        out = self.seeds(fam, self.m51_select(), "spectral", self.m51_random)
        self._cache["m51_seeds"] = out
        return out

    def m51_chosen(self) -> tuple[m5.Config, np.ndarray, dict]:
        sd = self.m51_seeds()
        phi, r = sd["_chosen"]
        return self.m51_select(), phi, r

    # M5.2, H-C.

    def with_mu(self, mu: np.ndarray, info: dict) -> None:
        """Sets this scope's mu^EB (the cross-fitted residual penalty, D-111); M5.1's specs do not depend on it."""
        self.sc = self.sc._replace(s=self.sc.s._replace(mu_eb=np.asarray(mu, dtype=np.float64), info={**info, "mu_source": "cross_fitted"}))
        self._cache = {k: v for k, v in self._cache.items() if not k.startswith(("hc", "hf"))}
        self._records = {k: v for k, v in self._records.items() if not k.startswith("M52")}

    def hc_source(self, cfg: m5.Config) -> m5.Config | None:
        """The fit an H-C path fit warm-starts from (§7.3, convex, so the start changes only the time): the next larger
        kappa_tau on the grid or on the downward extensions, the integer above a half step, nothing (LR3) at or above
        the grid's top."""
        grid = m5.TAU_GRID[self.sc.scale]
        if cfg.eT >= max(grid):
            return None
        up = math.ceil(cfg.eT) if m5._half_step(cfg.eT) else cfg.eT + 1
        return cfg._replace(eT=up)

    def hc_start(self, cfg: m5.Config) -> Callable:
        def start():
            src = self.hc_source(cfg)
            spec = self.spec(cfg)
            if src is None:
                phi0, info = m5.spectral_start(spec, self.sc.ref)
                return phi0, {**info, "kind": "path", "from": "LR3"}
            fam = self._families.get("M52")
            hit = None
            if fam is not None and fam.rule is not None:
                hit = self.stored(src, "path", fam.rule)
            hit = hit or self.stored(src, "path", None)
            if hit is None:
                hit = self.ensure(fam, src, True) if fam is not None else self.fit(src, "path", self.hc_start(src), None, beyond_grid=True)
            phi_s, r_s = hit
            return np.array(phi_s), {"kind": "path", "key": r_s["key"], "theta_sha256": m5.vector_sha(phi_s),
                                     "games_sha": self.sc.s.games_sha, "from": r_s["key"]}
        return start

    def hc_family(self) -> Family:
        grid = m5.TAU_GRID[self.sc.scale]
        return self.family("M52", m5.Config("M52", eR=HC_ER[0], eT=max(grid)), self.hc_start)

    def hc_select(self) -> m5.Config:
        """§7.3 with D-094: kappa_R in {1/2, 1, 2} by the scale's kappa_tau grid, each warm along kappa_tau from LR3; D-069's
        edge rule on kappa_tau at the best kappa_R; one half step (factor sqrt 2) toward the better kappa_tau neighbour,
        adopted at a gain of REFINE_THRESHOLD (D-132)."""
        if "hc" in self._cache:
            return self._cache["hc"]
        fam = self.hc_family()
        grid = sorted(m5.TAU_GRID[self.sc.scale], reverse=True)
        cands = []
        for eR in HC_ER:
            for eT in grid:
                cfg = m5.Config("M52", eR=eR, eT=eT)
                self.ensure(fam, cfg)
                cands.append(cfg)
        best = self.decide(fam, cands, "M5.2 kappa_R by kappa_tau: grid")
        for extension in range(tune.MAX_EXTENSIONS + 1):
            same = sorted({c.eT for c in cands if c.eR == best.eR})
            edge = best.eT - 1 if best.eT == min(same) else best.eT + 1 if best.eT == max(same) else None
            if edge is None or abs(edge) > m5.EXPONENT_RANGE:
                break
            if extension == tune.MAX_EXTENSIONS:
                self.flags.append(f"M5.2 kappa_tau: best 2**{best.eT} still at the edge after {tune.MAX_EXTENSIONS} extensions")
                break
            ext = best._replace(eT=edge)
            self.ensure(fam, ext, True)
            cands.append(ext)
            best = self.decide(fam, cands, "M5.2 kappa_tau: edge rule")
        if best.eR in (min(HC_ER), max(HC_ER)):
            self.flags.append(f"M5.2: kappa_R 2**{best.eR} is at the edge of its grid {HC_ER} (no edge rule on kappa_R in §7.3)")
        near = [c for c in cands if c.eR == best.eR and abs(c.eT - best.eT) == 1]
        toward = near[0] if len(near) == 1 else self.decide(fam, near, "M5.2 kappa_tau: better neighbour")
        half = best._replace(eT=best.eT + (0.5 if toward.eT > best.eT else -0.5))
        self.ensure(fam, half, True)
        if self.adopt(fam, best, half, "M5.2 kappa_tau: half step"):
            best = half
        self._cache["hc"] = best
        return best

    def hc_final(self) -> tuple[m5.Config, np.ndarray, dict]:
        cfg = self.hc_select()
        phi, r = self.final(self.hc_family(), cfg)
        return cfg, phi, r

    # M5.2F, H-F.

    def hf_start(self, cfg: m5.Config) -> Callable:
        def start():
            _, phi51, r51 = self.m51_chosen()
            return m5.from_lowrank(self.spec(cfg), phi51, r51)
        return start

    def hf_random(self, cfg: m5.Config, seed: int) -> Callable:
        return lambda: m5.random_start(self.spec(cfg), self.sc.ref, seed)

    def hf_base(self) -> m5.Config:
        sel = self.m51_select()
        return m5.Config("M52F", k=sel.k, eF=sel.eF, eS=sel.eS)

    def hf_family(self) -> Family:
        return self.family("M52F", self.hf_base()._replace(eR=HF_ER[0]), self.hf_start)

    def hf_select(self) -> m5.Config:
        """§7.3: kappa_R in {1/2, 1, 2, 4} at M5.1's selected k, kappa_F and kappa_S, each from M5.1's selected fit with
        R = 0, with D-069's edge rule."""
        if "hf" in self._cache:
            return self._cache["hf"]
        fam = self.hf_family()
        best = self.grid(fam, self.hf_base(), "eR", sorted(HF_ER), 1, "M5.2F kappa_R")
        self._cache["hf"] = best
        return best

    def hf_seeds(self) -> dict:
        if "hf_seeds" in self._cache:
            return self._cache["hf_seeds"]
        out = self.seeds(self.hf_family(), self.hf_select(), "from_m51", self.hf_random)
        self._cache["hf_seeds"] = out
        return out

    def nesting(self) -> dict:
        """§5.5 where M5.2F and M5.1 coincide: at its start (M5.1's selected fit, R = 0) H-F's objective equals M5.1's,
        and descent from there leaves H-F's fitted objective at most M5.1's (matched strength and factor penalties)."""
        cfg51, phi51, r51 = self.m51_chosen()
        cfg = self.hf_select()
        spec_f, spec_m = self.spec(cfg), self.spec(cfg51)
        phi0, _ = m5.from_lowrank(spec_f, phi51, r51)
        problem = m5.train_problem(self.sc.s, spec_m)
        cpu = lowrank.cpu_pass(problem, self.sc.s.base.threads)
        f_m = lowrank.objective(spec_m, cpu, phi51)[0]
        f_start = lowrank.objective(spec_f, cpu, phi0)[0]
        r_hf = self.record(self.hf_family(), cfg)
        rel = abs(f_start - f_m) / abs(f_m)
        checks = [check("M5.2F at R = 0 against M5.1 at its selected fit, relative F difference", rel,
                        f"at most {NESTING_TOLERANCE:g}", ok=rel <= NESTING_TOLERANCE),
                  check("M5.2F's fit from M5.1 has F at most M5.1's (relative excess)", (r_hf["f"] - f_m) / abs(f_m),
                        f"at most {NESTING_TOLERANCE:g}", ok=(r_hf["f"] - f_m) / abs(f_m) <= NESTING_TOLERANCE)]
        self.cx.hard.extend(checks)
        return _plain({"f_m51": f_m, "f_hf_start": f_start, "f_hf": r_hf["f"], "relative_start": rel, "checks": checks})


def hc_limit(st: Study) -> dict:
    """§5.5: H-C with tau above every singular value of LR3's tables and mu = LR3's group penalties equals LR3, here at
    the scope's LR3 reference and exponents, one CPU pass each."""
    sc = st.sc
    exps = sc.lr3.get("exps", m5.SELECTED)
    limit = m5.lr3_limit_spec(sc.s, sc.ref.theta, exps)
    lr3_problem = tune.problem(sc.s.base, "LR3", exps)
    f_limit = lowrank.objective(limit, lowrank.cpu_pass(lowrank.data_problem(limit, lr3_problem), sc.s.base.threads), sc.ref.theta)[0]
    f_lr3 = logistic.loss_grad(lr3_problem, sc.ref.theta, sc.s.base.threads)[0]
    rel = abs(f_limit - f_lr3) / abs(f_lr3)
    c = check(f"[{sc.name}] H-C at tau above every singular value against LR3, relative F difference", rel,
              f"at most {m5.LIMIT_TOLERANCE:g}", ok=rel <= m5.LIMIT_TOLERANCE)
    st.cx.hard.append(c)
    return _plain({"f_hc": f_limit, "f_lr3": f_lr3, "relative": rel, "check": c})


# Residual penalties (§5.4, D-111).

def residual_diagnostic(cx, halves: dict) -> dict:
    """D-111 on two half-fold M5.1 fits: the cross-fitted bracket with the linear one-step prediction L D / N and with the
    exact one (m5.exact_prediction). If mu^EB moves by less than MU_RULE in every group the linear prediction stays,
    otherwise the exact one is used (tested on planted worlds in tests/test_m5_d.py). HM7 reads the adopted share."""
    (sa, La), (sb, Lb) = halves["A"], halves["B"]
    ca, cb = sa.s.base.counts, sb.s.base.counts
    linear = m5.residual_eb(ca, cb, La, Lb, La, Lb)
    exact = m5.residual_eb(ca, cb, La, Lb, La, Lb, exact=True)
    change = np.abs(exact["mu_eb"] / linear["mu_eb"] - 1)
    rule = "linear" if float(change.max()) < MU_RULE else "exact"
    adopted = linear if rule == "linear" else exact
    share = np.asarray(adopted["share"])
    median = float(np.median(share))
    hm7 = "supported" if 0.1 <= median <= 0.5 else "refuted" if median < 0.05 or median > 0.7 else "unresolved"
    cx.log(f"residual diagnostic: largest relative change of mu^EB {change.max():.3f}; {rule} prediction adopted; "
           f"median share {median:.3f} ({hm7})")
    return _plain({"linear": linear, "exact": exact, "mu_change": change, "max_mu_change": float(change.max()), "rule_threshold": MU_RULE,
                   "rule": rule, "mu_eb": adopted["mu_eb"], "share": share, "hm7": {"median_share": median, "verdict": hm7,
                                                                                       "support": [0.1, 0.5], "refute": "below 0.05 or above 0.7"}})


# Stages: each builds its scopes and replays what it needs.

def scope_of(cx, name: str) -> Scope:
    if name not in cx.scopes:
        cx.scopes[name] = full_scope(cx) if name == "full" else pilot_scope(cx)
    return cx.scopes[name]


def study(cx, name: str, compute: bool = True) -> Study:
    key = (name, compute)
    if key not in cx.studies:
        cx.studies[key] = Study(cx, scope_of(cx, name), cx.gpu, compute)
    return cx.studies[key]


def halves_m51(cx, st: Study, verify: bool = False) -> dict:
    """Two half-fold M5.1 fits at st's selected configuration, spectral starts from LR3 fitted on the same half
    (§7.7 rule 1), to the tight stop with the restart protocol. verify adds their checks (the owning stage only)."""
    cfg = st.m51_select()
    if (st.sc.name, "halves") in cx.scopes:
        return cx.scopes[(st.sc.name, "halves")]
    st.release()
    out = {}
    for side in ("A", "B"):
        hs = Study(cx, half_scope(cx, st.sc, side), cx.gpu, st.compute)
        fam = Family("M51", "spectral", hs.m51_start, None, 0.0)
        phi, r = hs.final(fam, cfg)
        if st.compute and verify:
            hs.verify(cfg, phi, r, f"[{hs.sc.name}] half-fold M5.1", certify=False, allow_cap=True)
        out[side] = (hs, phi, r)
        hs.release()
    cx.scopes[(st.sc.name, "halves")] = out
    return out


def residual(cx, st: Study) -> dict:
    """The residual penalty of st's scope from its half-fold M5.1 fits, set on st (and its halves)."""
    if (st.sc.name, "residual") in cx.scopes:
        return cx.scopes[(st.sc.name, "residual")]
    halves = halves_m51(cx, st)
    cfg = st.m51_select()
    tables = {side: (hs.sc, lowrank.decompose(hs.spec(cfg), phi)[0]) for side, (hs, phi, _) in halves.items()}
    out = residual_diagnostic(cx, tables)
    st.with_mu(np.asarray(out["mu_eb"]), {"rule": out["rule"]})
    cx.scopes[(st.sc.name, "residual")] = out
    return out


def run_m51_sweep(cx, st: Study) -> dict:
    fam = st.m51_family()
    sweep = st.m51_sweep()
    return {"probe": st.probe_summary(fam, m5.Config("M51", k=M51_PROBE_K, eF=M51_EF)),
            "curve": [{"k": k, "key": r["key"], "mode": r["mode"], "validation": r["validation"], "f_per_game": r["f_per_game"],
                       "ranks": (r.get("diagnostics") or {}).get("ranks"),
                       "certificate_max": max(r["diagnostics"]["certificate"]) if r.get("diagnostics") else None} for k, r in sweep.items()],
            "fits": [fit_summary(r) for r in sweep.values()]}


def run_m51_select(cx, st: Study) -> dict:
    with st.replaying():
        st.m51_sweep()
    cfg = st.m51_select()
    return {"selected": m5.config_key(cfg), "steps": [s for s in st.steps if s["family"] == "M51"], "flags": family_flags(st.flags, "M5.1"),
            "configurations": len(st.done.get("M51", [])),
            "fits": [fit_summary(st.record(st.m51_family(), c)) for c in st.done["M51"]]}


def run_m51_seeds(cx, st: Study) -> dict:
    with st.replaying():
        st.m51_select()
    sd = st.m51_seeds()
    cfg = st.m51_select()
    phi, r = sd["_chosen"]
    out = {k: v for k, v in sd.items() if k != "_chosen"}
    out["verify"] = st.verify(cfg, phi, r, f"[{st.sc.name}] selected M5.1 ({sd['chosen']} start)", certify=True, allow_cap=True)
    out["others"] = {}
    for name in out["runs"]:
        if name != sd["chosen"]:
            lineage = "spectral" if name == "spectral" else name
            hit = st.stored(cfg, lineage, None)
            if hit is not None:
                out["others"][name] = st.verify(cfg, *hit, f"[{st.sc.name}] M5.1 seed {name}", certify=False, allow_cap=True, hard=False)
    v = out["validation_spread"]
    out["hm6"] = {"validation_spread": v, "verdict": "supported" if v <= HM6_SUPPORT else "refuted" if v > HM6_REFUTE else "unresolved"}
    out["selected_fit"] = fit_summary(r)
    return out


def run_halves_m51(cx, st: Study) -> dict:
    with st.replaying():
        st.m51_select()
    halves = halves_m51(cx, st, verify=True)
    return {"config": m5.config_key(st.m51_select()), "half_key": hex(HALF_KEY),
            "halves": {side: {"scope": hs.sc.name, "games": len(hs.sc.s.base.data.train.y), "lr3": hs.sc.lr3, "fit": fit_summary(r)}
                       for side, (hs, _, r) in halves.items()}}


def run_hc(cx, st: Study) -> dict:
    with st.replaying():
        res = residual(cx, st)
    fam = st.hc_family()
    cfg, phi, r = st.hc_final()
    grid = m5.TAU_GRID[st.sc.scale]
    out = {"mu_rule": res["rule"], "mu_eb": res["mu_eb"], "probe": st.probe_summary(fam, m5.Config("M52", eR=HC_ER[0], eT=max(grid))),
           "selected": m5.config_key(cfg), "steps": [s for s in st.steps if s["family"] == "M52"], "flags": family_flags(st.flags, "M5.2"),
           "configurations": len(st.done.get("M52", [])), "path": [fit_summary(st.record(fam, c)) for c in st.done["M52"]],
           "final": fit_summary(r), "ranks": (r.get("diagnostics") or {}).get("ranks")}
    out["verify"] = st.verify(cfg, phi, r, f"[{st.sc.name}] selected M5.2 (H-C)", certify=True, allow_cap=False)
    if st.compute:
        out["limit"] = hc_limit(st)
    return out


def run_hf(cx, st: Study) -> dict:
    with st.replaying():
        res = residual(cx, st)
        st.m51_seeds()
    fam = st.hf_family()
    sel = st.hf_select()
    sd = st.hf_seeds()
    phi, r = sd["_chosen"]
    out = {"mu_rule": res["rule"], "probe": st.probe_summary(fam, st.hf_base()._replace(eR=HF_ER[0])), "selected": m5.config_key(sel),
           "steps": [s for s in st.steps if s["family"] == "M52F"], "flags": family_flags(st.flags, "M5.2F"),
           "configurations": len(st.done.get("M52F", [])),
           "fits": [fit_summary(st.record(fam, c)) for c in st.done["M52F"]], "seeds": {k: v for k, v in sd.items() if k != "_chosen"},
           "selected_fit": fit_summary(r)}
    out["verify"] = st.verify(sel, phi, r, f"[{st.sc.name}] selected M5.2F ({sd['chosen']} start)", certify=True, allow_cap=True)
    if st.compute:
        out["nesting"] = st.nesting()
    return out


def halves_hybrid(cx, st: Study, verify: bool = False) -> dict:
    """Two half-fold H-C fits from the half's LR3 and two half-fold M5.2F fits from the half's M5.1 fit, at the selected
    configurations, with the scope's cross-fitted mu^EB and each half's own lambda^EB (§5.7, D-105)."""
    if (st.sc.name, "halves_hybrid") in cx.scopes:
        return cx.scopes[(st.sc.name, "halves_hybrid")]
    res = residual(cx, st)
    hc, hf = st.hc_select(), st.hf_select()
    cfg51 = st.m51_select()
    halves = halves_m51(cx, st)
    st.release()
    out = {}
    for side, (hs0, phi51, r51) in halves.items():
        hs = Study(cx, hs0.sc, cx.gpu, st.compute)
        hs.with_mu(np.asarray(res["mu_eb"]), {"rule": res["rule"], "source": f"cross-fitted on {st.sc.name}'s halves"})

        def start_c(c, hs=hs):
            def thunk():
                phi0, info = m5.spectral_start(hs.spec(c), hs.sc.ref)
                return phi0, {**info, "kind": "path", "from": "LR3"}
            return thunk

        def start_f(c, hs=hs, phi51=phi51, r51=r51):
            return lambda: m5.from_lowrank(hs.spec(c), phi51, r51)

        phi_c, r_c = hs.final(Family("M52", "path", start_c, None, 0.0), hc)
        phi_f, r_f = hs.final(Family("M52F", "from_m51", start_f, None, 0.0), hf)
        if st.compute and verify:
            hs.verify(hc, phi_c, r_c, f"[{hs.sc.name}] half-fold M5.2", certify=False, allow_cap=False)
            hs.verify(hf, phi_f, r_f, f"[{hs.sc.name}] half-fold M5.2F", certify=False, allow_cap=True)
        out[side] = {"study": hs, "hc": (phi_c, r_c), "hf": (phi_f, r_f), "m51": (phi51, r51)}
        hs.release()
    cx.scopes[(st.sc.name, "halves_hybrid")] = out
    return out


def run_halves_hybrid(cx, st: Study) -> dict:
    with st.replaying():
        residual(cx, st)
        st.hc_select()
        st.hf_select()
    out = halves_hybrid(cx, st, verify=True)
    return {"hc": m5.config_key(st.hc_select()), "hf": m5.config_key(st.hf_select()),
            "halves": {side: {"scope": h["study"].sc.name, "hc": fit_summary(h["hc"][1]), "hf": fit_summary(h["hf"][1])}
                       for side, h in out.items()}}


def run_residual(cx, st: Study) -> dict:
    with st.replaying():
        out = residual(cx, st)
    return {**out, "config": m5.config_key(st.m51_select())}


def stage_pilot(cx) -> dict:
    """The 500k pilot (D-086, §7.7, D-124): every training step of D on the pilot's games, then its evaluation, which
    reads only the pilot's own fits. Its results set no full-scale value."""
    from scripts.q1_4 import m5_eval
    st = study(cx, "pilot")
    out = {"scope": st.sc.name, "games": len(st.sc.s.base.data.train.y), "games_sha": st.sc.s.games_sha, "lr3": st.sc.lr3,
           "subsample_key": hex(SUBSAMPLE_KEYS[0])}
    for name, fn in (("m51_sweep", run_m51_sweep), ("m51_select", run_m51_select), ("m51_seeds", run_m51_seeds),
                     ("halves_m51", run_halves_m51), ("residual_diagnostic", run_residual), ("hc_path", run_hc), ("hf", run_hf),
                     ("halves_hybrid", run_halves_hybrid)):
        t0 = time.time()
        out[name] = fn(cx, st)
        out[name]["seconds"] = round(time.time() - t0, 1)
        cx.log(f"pilot {name} done in {out[name]['seconds']:.0f} s")
    st.release()
    out["evaluate"] = m5_eval.evaluate(cx, st, references=False)
    return out


def full_stage(fn, compute: bool = True):
    def runner(cx) -> dict:
        st = study(cx, "full", compute)
        out = fn(cx, st)
        out.update(scope=st.sc.name, games=len(st.sc.s.base.data.train.y), games_sha=st.sc.s.games_sha)
        return out
    return runner


def stage_evaluate(cx) -> dict:
    from scripts.q1_4 import m5_eval
    st = study(cx, "full", compute=False)
    return m5_eval.evaluate(cx, st, references=not cx.args.smoke)


def stage_m53(cx) -> dict:
    from scripts.q1_4 import m5_m53
    return m5_m53.analyse(cx, study(cx, "full", compute=False))


RUNNERS = {"pilot": stage_pilot, "m51_sweep": full_stage(run_m51_sweep), "m51_select": full_stage(run_m51_select),
           "m51_seeds": full_stage(run_m51_seeds), "halves_m51": full_stage(run_halves_m51),
           "residual_diagnostic": full_stage(run_residual), "hc_path": full_stage(run_hc), "hf": full_stage(run_hf),
           "halves_hybrid": full_stage(run_halves_hybrid), "evaluate": stage_evaluate, "m53": stage_m53}
D_STAGES = tuple(RUNNERS)
T_STAGES = ("t_gates", "t_penalty", "t_tune", "t_control", "t_halves", "t_evaluate", "t_residuals", "t_export", "t_crosscheck")


def targeted_stage(name: str) -> Callable:
    """A stage of the targeted study (scripts.q1_4.m5_t, D-137), imported when it runs."""
    def runner(cx) -> dict:
        from scripts.q1_4 import m5_t
        return m5_t.RUNNERS[name](cx)
    return runner


RUNNERS.update({name: targeted_stage(name) for name in T_STAGES})
STAGES = tuple(RUNNERS)


class Context:
    """What D's stages read: the arguments, the log, the data, the training fold's setup, the run's hard checks, whether
    fits run on CUDA, the output folder, and the scopes and studies built so far in this process."""

    def __init__(self, args, log, data: q14.Data, s: m5.Setup, gpu: bool):
        self.args, self.log, self.data, self.s, self.gpu = args, log, data, s, gpu
        self.hard = list(s.base.hard)
        self.root = d_dir(args)
        self.scopes, self.studies = {}, {}


def d_dir(args) -> Path:
    """d/ for checkpoint D's stages, t/ for the targeted study's."""
    targeted = set(args.stages.split(",")) <= set(T_STAGES)
    return args.out / ("m5_smoke" if args.smoke else "m5") / ("t" if targeted else "d")


def run(args, data: q14.Data, reference_tau2, log, devices: dict) -> dict:
    """Every requested D stage in STAGES order on one context; a failed hard check stops the later stages."""
    from scripts.q1_3.splits import finish
    t0 = time.time()
    asked = set(args.stages.split(","))
    targeted = asked <= set(T_STAGES)
    if not targeted and asked & set(T_STAGES):
        raise SystemExit("a run is either checkpoint D's stages or the targeted study's, not both")
    files = m5.FILES + FILES
    if targeted:
        from scripts.q1_4 import m5_t
        m5_t.require_plan_code(args)
        files += m5_t.FILES
    s = m5.make_setup(data, reference_tau2, args.threads)
    cx = Context(args, log, data, s, devices["device_actual"] == "cuda")
    if not args.allow_cpu_fallback:
        cx.hard.append(check("fits ran on the requested device (no CPU fallback)", devices["device_actual"], devices["device_requested"]))
    wanted = [st for st in STAGES if st in args.stages.split(",")]
    stage_dir = cx.root / "stages" / args.name
    stage_dir.mkdir(parents=True, exist_ok=True)
    log(f"{'targeted study' if targeted else 'checkpoint D'}: {len(data.train.y):,} training games; stages {wanted}; devices {devices}")
    results, skipped = {}, []
    try:
        for st in wanted:
            if any(not h["ok"] for h in cx.hard):
                skipped.append(st)
                log(f"stage {st} not run: an earlier hard check failed")
                continue
            ts, before = time.time(), len(cx.hard)
            results[st] = RUNNERS[st](cx)
            results[st].update(seconds=round(time.time() - ts, 1), hard=cx.hard[before:], finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            m5._write(stage_dir / f"{st}.json", results[st])
            log(f"stage {st} done in {results[st]['seconds']:.0f} s")
    finally:
        for study_ in cx.studies.values():
            if study_.gpu:
                study_.release()
    r = {"hard": cx.hard, "sources": data.sources, "name": args.name, "smoke": args.smoke, **devices, "threads": args.threads,
         "train_games": len(data.train.y), "validation_games": len(data.validation.y), "stages": results, "skipped_stages": skipped,
         "checkpoint": "T" if targeted else "D"}
    finish(r, t0, files)
    if cx.gpu:
        from scripts.q1_4 import m5_guard
        r["hard"] = [h for h in r["hard"] if not h["check"].startswith("peak private memory under")]
        r["hard"] += m5.policy_checks(m5_guard.GPU_POLICY, r["run"]["memory"], m5.WATCHDOG)
    if m5.WATCHDOG is not None:
        # The results exist, so a breach here fails the record instead of discarding it, and a pause request waits for the
        # runner, which reads it before the next experiment.
        breach = m5.WATCHDOG.violation(force=True)
        if breach and not breach.startswith("pause requested"):
            r["hard"].append(check("watchdog: the last sample keeps the policy", breach, None, ok=False))
        r["hard"] += m5.WATCHDOG.checks()
        r["run"]["watchdog"] = m5.WATCHDOG.summary()
    return r
