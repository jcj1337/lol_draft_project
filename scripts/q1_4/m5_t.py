"""The targeted hybrid study, plan B (docs/research/Q1.4_M5T.md; D-137, D-140 to D-145): one full-scale M5.2F against
LR3 and against a control without shared structure. scripts.q1_4.m5 runs these stages under scripts/q1_4/plans/t.json;
the evaluation, the residual analysis and the export are scripts.q1_4.m5_t_eval.

M5.2F's objective is fitted in its convex form (M5T §3.1). A hybrid configuration is m5.Config("M52F", k=0, eF, eS, eR):
k = 0 says no rank cap, and hybrid_spec gives it the factorized form's own gamma_g = kappa_F sqrt(lambda_g) (lanes
sqrt(2 lambda_g)), mu_g = kappa_R mu_g^EB and strength penalty, so the two forms share one optimum whenever a cap k does
not bind. The fits, stores, decisions, early-stop probe, restart protocol and checks are scripts.q1_4.m5_d.Study's.

    t_gates       On the pilot's 500k games: the convex solver from LR3 at the pilot's selected penalties against the
                  pilot's stored factorized fit (equivalence()), and the control at 500k.
    t_penalty     Two half-fold M5.1 fits at HALF_CFG with the whole fold's lambda, D-111's diagnostic and mu^EB.
    t_tune        M5T §3.4's staged search and the selected hybrid's tight fit with its checks.
    t_control     LR3 with ridge kappa_R times the pooled estimate at the hybrid's kappa_S, tuned on kappa_R.
    t_halves      The selected hybrid on the two half folds.
    t_crosscheck  The factorized form at the selected penalties from a random start, against the hybrid, with a rank cap
                  above every rank the convex fit has (cross_cap): at a cap that binds the two forms are different models.

The control is the convex form with its threshold at 2**OFF of the bulk edge, above every singular value, where L = 0
and the objective is LR3's with ridge mu (§5.5). So the hybrid and the control differ in shared structure and in the
estimator behind their ridge, and run on the same solver and device. Both facts are hard checks.

A smoke run uses the 3,000-game subsample, half of it for t_gates, and fits its own factorized reference.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Iterator

import numpy as np

from scripts.q1_3.splits import check
from scripts.q1_4 import m5, m5_d, m5_guard, pooled, tune
from scripts.q1_4 import logistic as q14
from scripts.q1_4.evaluate import group_name
from src import logistic, lowrank, splits
from src.evaluation import sigmoid
from src.logistic import GROUPS
from src.splits import SUBSAMPLE_KEYS

FILES = ("scripts/q1_4/m5_t.py", "scripts/q1_4/m5_t_eval.py", "src/engine/artifact.py", "src/engine/value.py")
START = m5.Config("M52F", k=0, eF=2)
HALF_CFG = m5.Config("M51", k=16, eF=2)
SMOKE_REFERENCE = m5.Config("M52F", k=16, eF=2)
OFF = m5.EXPONENT_RANGE
CONTROL_ER = (-2, -1, 0)
CROSS_STEP, CROSS_SEED = 16, 1
STEPS = {"eR": 1, "eF": 1, "eS": 2}
NAME = {"eR": "kappa_R", "eF": "kappa_F", "eS": "kappa_S"}
VALIDATION_AGREEMENT = tune.TARGET_VALIDATION
SETTLE_ROUNDS = 6


def require_plan_code(args) -> None:
    """A planned run's fingerprint must cover this study's files as well as m5's and m5_d's."""
    if args.plan is None:
        return
    missing = sorted(set(FILES) - set(m5_guard.load_plan(args.plan)["code"]))
    if missing:
        raise SystemExit(f"{args.plan} must list the targeted study's files under \"code\"; missing {missing}")


def ready(cx) -> None:
    """Before intensive computation: the watchdog runs and every mandatory reading is real, on the GPU too (D-141)."""
    dog = m5.WATCHDOG
    if dog is None:
        raise SystemExit("no watchdog is active; intensive computation may not start")
    if cx.gpu:
        import torch
        torch.zeros(1, device="cuda")
    dog.check_now("before intensive computation")
    bad = [c for c in dog.checks() if not c["ok"]]
    if bad:
        raise SystemExit(f"the watchdog has no valid measurements: {bad}")
    cx.log(f"[watchdog] active, enforced {dog.enforced}; sample {dog.samples[-1]}")


def cross_cap(ranks) -> int:
    """The cross-check's k: the smallest multiple of CROSS_STEP, at least the largest k of M5.1's grid, that leaves every
    table's rank below its cap (k, or 2k for a lane)."""
    need = max(int(r) // (2 if lowrank.is_lane(g) else 1) for g, r in enumerate(ranks))
    return max(m5.KS[-1], CROSS_STEP * (need // CROSS_STEP + 1))


def hybrid_spec(s: m5.Setup, cfg: m5.Config) -> lowrank.Spec:
    """M5.2F's penalties at cfg in the convex form."""
    pen = s.base.pen
    return lowrank.make_spec(s.base.layout, "convex", 0, s.seen, 2.0 ** cfg.eS * pen["strength_lambda"],
                             lowrank.factor_gamma(pen["group_lambda"], 2.0 ** cfg.eF), 2.0 ** cfg.eR * s.mu_eb)


class HybridStudy(m5_d.Study):
    """m5_d.Study with the convex M5.2F (k = 0) as a family and M5T §3.4's staged search."""

    def spec(self, cfg: m5.Config) -> lowrank.Spec:
        return hybrid_spec(self.sc.s, cfg) if cfg.family == "M52F" and cfg.k == 0 else super().spec(cfg)

    def check(self, cfg: m5.Config, beyond_grid: bool) -> m5.Config:
        if cfg.family == "M52F" and (cfg.k == 0 or (cfg.k > m5.KS[-1] and cfg.k % CROSS_STEP == 0)):
            super().check(cfg._replace(k=m5.KS[0]), beyond_grid)
            return cfg
        return super().check(cfg, beyond_grid or cfg.eT == OFF)

    def lineage(self, name: str) -> str:
        return "from_lr3"

    def fit(self, cfg, lineage, start, rule, probe=None, beyond_grid=False, phi_ref=None):
        t0 = time.time()
        out = super().fit(cfg, lineage, start, rule, probe, beyond_grid, phi_ref)
        if self.compute:
            done = self.cx.scopes.setdefault("progress", [])
            done.append(time.time() - t0)
            self.cx.log(f"[progress] {self.sc.name}: {len(done)} fits asked for in this process, {sum(done) / 3600:.2f} h in fits")
        return out

    def verify(self, cfg, phi, r, name, certify, allow_cap, hard=True) -> dict:
        """The games go to the GPU before the CPU rescoring. A replay has no copy there yet, and the upload's temporaries
        on top of the rescoring's buffers took private commit past D-121's limit at full scale."""
        if self.gpu and r["device"] == "cuda":
            self.data_pass(self.spec(cfg))
        return super().verify(cfg, phi, r, name, certify, allow_cap, hard)

    def from_lr3(self, cfg: m5.Config) -> Callable:
        return lambda: m5.spectral_start(self.spec(cfg), self.sc.ref)

    def hybrid_family(self) -> m5_d.Family:
        return self.family("M52F", START, self.from_lr3)

    def refine(self, fam: m5_d.Family, cfg: m5.Config, field: str, why: str) -> m5.Config:
        """One step of field to each side of cfg, the better side adopted at a gain of tune.REFINE_THRESHOLD, then
        D-069's edge rule: further steps the same way while each gains the threshold, at most tune.MAX_EXTENSIONS. A field
        searched again answers for itself, so its earlier edge flag is dropped."""
        self.flags = [f for f in self.flags if not f.startswith(f"M5.2F {NAME[field]}")]
        here = getattr(cfg, field)
        sides = [cfg._replace(**{field: here + d}) for d in (-STEPS[field], STEPS[field]) if abs(here + d) <= m5.EXPONENT_RANGE]
        for c in sides:
            self.ensure(fam, c, True)
        best = self.decide(fam, sides, f"{why}: neighbours")
        if not self.adopt(fam, cfg, best, why):
            return cfg
        step = getattr(best, field) - here
        for extension in range(tune.MAX_EXTENSIONS + 1):
            further = best._replace(**{field: getattr(best, field) + step})
            if extension == tune.MAX_EXTENSIONS or abs(getattr(further, field)) > m5.EXPONENT_RANGE:
                self.flags.append(f"{why}: 2**{getattr(best, field)} still at the edge after {extension} extensions")
                return best
            self.ensure(fam, further, True)
            if not self.adopt(fam, best, further, f"{why}: edge"):
                return best
            best = further

    def select(self) -> m5.Config:
        """M5T §3.4: kappa_R, kappa_F, kappa_S, and kappa_R again if one of the last two moved."""
        if "hybrid" not in self._cache:
            fam = self.hybrid_family()
            first = cfg = self.refine(fam, START, "eR", "M5.2F kappa_R")
            for field in ("eF", "eS"):
                cfg = self.refine(fam, cfg, field, f"M5.2F {NAME[field]}")
            if cfg != first:
                cfg = self.refine(fam, cfg, "eR", "M5.2F kappa_R recheck")
            self._cache["hybrid"] = cfg
        return self._cache["hybrid"]

    def selected(self) -> tuple[m5.Config, np.ndarray, dict]:
        cfg = self.select()
        return cfg, *self.final(self.hybrid_family(), cfg)

    def settled(self, search: Callable):
        """search()'s result once repeating it fits nothing new. The winner's tight fit replaces its early value, which can
        bring another comparison inside the margin and ask for a tight fit that a replaying stage may not compute."""
        for _ in range(SETTLE_ROUNDS):
            stored = len(list(self.sc.store.root.glob("*.npy")))
            self._cache, self._families, self.done, self.steps, self.flags = {}, {}, {}, [], []
            out = search()
            if len(list(self.sc.store.root.glob("*.npy"))) == stored:
                return out
        raise SystemExit(f"{self.sc.name}: the search still asks for new fits after {SETTLE_ROUNDS} rounds")


# Scopes and studies.

def full_study(cx, compute: bool = True) -> HybridStudy:
    key = ("hybrid", compute)
    if key not in cx.studies:
        cx.studies[key] = HybridStudy(cx, m5_d.scope_of(cx, "full"), cx.gpu, compute)
    return cx.studies[key]


def half_scope(cx, parent: m5_d.Scope, side: str) -> m5_d.Scope:
    """m5_d.half_scope with lambda^EB from the whole fold, because a half fold's per-patch estimate can sit at its floor
    (M5T §3.2, D-142). Counts and seen sets stay the half's own."""
    sc = m5_d.half_scope(cx, parent, side)
    return sc._replace(s=sc.s._replace(base=sc.s.base._replace(pen=parent.s.base.pen)))


def penalty(cx, st: HybridStudy, verify: bool = False) -> dict:
    """The cross-fitted mu^EB of st's scope from two half-fold M5.1 fits at HALF_CFG, set on st."""
    def adopt(out: dict) -> dict:
        st.with_mu(np.asarray(out["mu_eb"]), {"rule": out["rule"], "source": f"half-fold M5.1 at {out['config']}"})
        return out

    if (st.sc.name, "penalty") in cx.scopes:
        out = cx.scopes[(st.sc.name, "penalty")]
        return out if np.array_equal(st.sc.s.mu_eb, out["mu_eb"]) else adopt(out)
    st.release()
    tables, fits = {}, {}
    for side in ("A", "B"):
        hs = HybridStudy(cx, half_scope(cx, st.sc, side), cx.gpu, st.compute)
        phi, r = hs.final(m5_d.Family("M51", "spectral", hs.m51_start, None, 0.0), HALF_CFG)
        if st.compute and verify:
            hs.verify(HALF_CFG, phi, r, f"[{hs.sc.name}] half-fold M5.1", certify=False, allow_cap=True)
        counts_only = hs.sc._replace(s=hs.sc.s._replace(base=hs.sc.s.base._replace(data=None, column_counts=None)))
        tables[side] = (counts_only, lowrank.decompose(hs.spec(HALF_CFG), phi)[0])
        fits[side] = {"games": len(hs.sc.s.base.data.train.y), "lr3": hs.sc.lr3, "fit": m5_d.fit_summary(r)}
        st.touched.update({f"{side}:{k}": v for k, v in hs.touched.items()})
        hs.release()
        del hs
    diag = m5_d.residual_diagnostic(cx, tables)
    diag.pop("hm7")
    out = cx.scopes[(st.sc.name, "penalty")] = {**diag, "config": m5.config_key(HALF_CFG), "halves": fits}
    return adopt(out)


def control_study(cx, sc: m5_d.Scope, compute: bool, store: str) -> HybridStudy:
    """The control's study: sc with mu^EB the pooled estimate, lambda^EB_pooled = 1 / (16 tau^2) of the pooled counting
    control on sc's own games, and its own fit store."""
    lam = 1 / (16 * np.asarray(pooled.tau2(sc.s.base.counts, q14.EB_PRIOR)))
    s = sc.s._replace(mu_eb=lam, info={"mu_source": "pooled tau2"})
    return HybridStudy(cx, sc._replace(name=store, s=s, store=tune.Store(cx.root / "fits" / store)), cx.gpu, compute)


def control_cfg(eS: int, eR: int) -> m5.Config:
    return m5.Config("M52", eR=eR, eS=eS, eT=OFF)


def control_family(ct: HybridStudy, eS: int) -> m5_d.Family:
    return ct.family("M52", control_cfg(eS, CONTROL_ER[1]), ct.from_lr3)


def control_selected(ct: HybridStudy, eS: int) -> tuple[m5.Config, np.ndarray, dict]:
    """kappa_R in {1/4, 1/2, 1} with D-069's edge rule at the hybrid's kappa_S (M5T §3.5), then the tight fit."""
    fam = control_family(ct, eS)
    if "control" not in ct._cache:
        ct._cache["control"] = ct.grid(fam, control_cfg(eS, 0), "eR", CONTROL_ER, 1, "control kappa_R", beyond=True)
    cfg = ct._cache["control"]
    return cfg, *ct.final(fam, cfg)


def control_checks(ct: HybridStudy, cfg: m5.Config, phi: np.ndarray, r: dict, name: str) -> list[dict]:
    """The control has no shared structure, and its objective is LR3's with ridge mu."""
    s, spec = ct.sc.s, ct.spec(cfg)
    ridge = tune.problem(s.base, "LR3", m5.SELECTED)._replace(
        penalty=logistic.penalty_vector(s.base.layout, spec.strength_lambda, spec.mu))
    f = logistic.loss_grad(ridge, phi, s.base.threads)[0]
    rel = abs(f - r["f"]) / abs(f)
    return [check(f"{name}: tables with shared structure", int(np.sum(lowrank.ranks(spec, phi) > 0)), 0),
            check(f"{name}: objective against LR3's with the same ridge, relative difference", rel, f"at most {m5.LIMIT_TOLERANCE:g}",
                  ok=rel <= m5.LIMIT_TOLERANCE)]


# The equivalence of the two solvers (M5T §3.1 and §3.6).

def weighted_corr(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> float | None:
    """The correlation of x and y about zero with weights w, None when either is zero. Both arguments are gauge-fixed or
    centred tables, whose weighted mean is zero by construction."""
    den = np.sqrt((w * x * x).sum() * (w * y * y).sum())
    return float((w * x * y).sum() / den) if den > 0 else None


def equivalence(s: m5.Setup, spec_c: lowrank.Spec, phi_c: np.ndarray, spec_f: lowrank.Spec, phi_f: np.ndarray, name: str) -> dict:
    """The convex fit phi_c against the factorized fit phi_f of one objective: matched penalties, both objectives at both
    solutions, gradients, ranks against the cap, recovery of L, R and the strengths, and validation predictions. The hard
    checks are the brief's gate (|F_f - F_c| / N at most 1e-8), no convex rank at the factorized cap, matched penalties and
    D-064's validation tolerance."""
    n, layout = len(s.base.data.train.y), s.base.layout
    data_pass = lowrank.cpu_pass(m5.train_problem(s, spec_c), s.base.threads)
    f_c, g_c = lowrank.objective(spec_c, data_pass, phi_c)
    f_f, g_f = lowrank.objective(spec_f, data_pass, phi_f)
    beta_f = lowrank.theta(spec_f, phi_f)
    f_cf, g_cf = lowrank.objective(spec_c, data_pass, beta_f)
    d = lowrank.diagonal(spec_c, s.base.column_counts, phi_c)
    matched = max(float(np.max(np.abs(spec_c.gamma / spec_f.gamma - 1))), float(np.max(np.abs(spec_c.mu / spec_f.mu - 1))),
                  abs(spec_c.strength_lambda / spec_f.strength_lambda - 1))
    cap = np.array([2 * spec_f.k if lowrank.is_lane(g) else spec_f.k for g in range(len(GROUPS))])
    rank_c, rank_f = lowrank.ranks(spec_c, phi_c), lowrank.ranks(spec_f, phi_f)
    (Lc, Rc), (Lf, Rf) = lowrank.decompose(spec_c, phi_c), lowrank.decompose(spec_f, phi_f)
    w = np.ones_like(Lc)
    parts = {}
    for label, a, b in (("shared L", Lc, Lf), ("residual R", Rc, Rf), ("table L + R", Lc + Rc, Lf + Rf)):
        parts[label] = {"max_difference": float(np.abs(a - b).max()), "rms_difference": float(np.sqrt(np.mean((a - b) ** 2))),
                        "rms": float(np.sqrt(np.mean(a ** 2))), "correlation": weighted_corr(w, a, b)}
    size = layout.strength_size
    parts["strengths"] = {"max_difference": float(np.abs(phi_c[:size] - beta_f[:size]).max()), "rms": float(np.sqrt(np.mean(phi_c[:size] ** 2)))}
    zc, zf = (tune.validation_logits(s.base, "LR3", th) for th in (lowrank.theta(spec_c, phi_c), beta_f))
    dp = np.abs(sigmoid(zc) - sigmoid(zf))
    y = s.base.data.validation.y
    dv = abs(float(q14.nll(zc, y).mean()) - float(q14.nll(zf, y).mean()))
    gap = (f_f - f_c) / n
    checks = [check(f"{name}: penalties of the two forms, largest relative difference", matched, "at most 1e-12", ok=matched <= 1e-12),
              check(f"{name}: |F_factorized - F_convex| / N", abs(gap), f"at most {m5.EQUIVALENCE_GAP:g}", ok=abs(gap) <= m5.EQUIVALENCE_GAP),
              check(f"{name}: convex ranks below the factorized cap, tables at or above it",
                    [group_name(g) for g in np.flatnonzero(rank_c >= cap)], []),
              check(f"{name}: validation loss difference", dv, f"at most {VALIDATION_AGREEMENT:g}", ok=dv <= VALIDATION_AGREEMENT)]
    return m5_d._plain({"games": n, "f_convex": f_c, "f_factorized": f_f, "gap_per_game": gap,
                        "f_convex_at_factorized": f_cf, "convex_form_minus_factorized_form_relative": (f_cf - f_f) / abs(f_f),
                        "gradient": {"convex": float(np.linalg.norm(g_c)), "factorized": float(np.linalg.norm(g_f)),
                                     "convex_form_at_factorized": float(np.linalg.norm(g_cf)),
                                     "decrement_per_game_convex": float(0.5 * np.sum(g_c * g_c / d)) / n,
                                     "decrement_per_game_at_factorized": float(0.5 * np.sum(g_cf * g_cf / d)) / n},
                        "k": spec_f.k, "ranks_convex": rank_c, "ranks_factorized": rank_f, "cap": cap,
                        "largest_rank_over_cap": float((rank_c / cap).max()), "components": parts,
                        "prediction": {"max_probability_difference": float(dp.max()), "rms_probability_difference": float(np.sqrt(np.mean(dp ** 2))),
                                       "validation_loss_difference": dv}, "checks": checks})


# Stages.

def pilot_reference(cx) -> tuple[m5_d.Scope, m5.Config, lowrank.Spec, np.ndarray, dict]:
    """The pilot's scope with its cross-fitted mu^EB and its selected factorized M5.2F, replayed from checkpoint D's store
    under the current code and data. A smoke run fits SMOKE_REFERENCE on the pilot's smoke games instead."""
    if cx.args.smoke:
        s = m5.subset(cx.s, splits.subsample(cx.data.rowid, np.ones(len(cx.data.train.y), bool), m5.SMOKE_GAMES // 2, SUBSAMPLE_KEYS[0]))
        store = tune.Store(cx.root / "fits" / "pilot")
        ref, r3 = m5_d.lr3_fit(cx, s, m5.SELECTED, store, "smoke_pilot")
        sc = m5_d.Scope("pilot", s, ref, store, "pilot", {"key": ref.key, "exps": m5.SELECTED, "validation": r3["validation"]})
        st = m5_d.Study(cx, sc, cx.gpu)
        phi, r = st.final(m5_d.Family("M52F", "from_m51", lambda c: (lambda: m5.spectral_start(st.spec(c), ref)), None, 0.0), SMOKE_REFERENCE)
        spec = st.spec(SMOKE_REFERENCE)
        st.release()
        return sc, SMOKE_REFERENCE, spec, phi, r
    dx = copy.copy(cx)
    dx.root, dx.scopes, dx.studies = cx.args.out / "m5" / "d", {}, {}
    st = m5_d.Study(dx, m5_d.pilot_scope(dx), cx.gpu, compute=False)
    m5_d.residual(dx, st)
    phi, r = st.hf_seeds()["_chosen"]
    cfg = st.hf_select()
    return st.sc, cfg, st.spec(cfg), phi, r


def paired(cx, s: m5.Setup, thetas: dict, pairs) -> dict:
    """Paired validation comparisons of LR3-shaped thetas, raw and with each model's cross-fitted slope."""
    from scripts.q1_3.benchmark import est, nll
    from scripts.q1_4 import m5_eval
    from src.evaluation import mean
    va = cx.data.validation
    base = s.base.counts.alpha[va.platform]
    out = {"validation": {}, "slopes": {}, "raw": {}, "calibrated": {}}
    raw, cal = {}, {}
    for name, th in thetas.items():
        z = tune.validation_logits(s.base, "LR3", th)
        raw[name] = nll(z, va.y)
        zc, out["slopes"][name] = m5_eval.calibrated(z, base, va.y)
        cal[name] = nll(zc, va.y)
        out["validation"][name] = {"raw": float(raw[name].mean()), "calibrated": float(cal[name].mean())}
    for a, b in pairs:
        for kind, loss in (("raw", raw), ("calibrated", cal)):
            out[kind][f"{a} - {b}"] = est(mean(loss[b] - loss[a]), cx.data.player)
    return out


def stage_gates(cx) -> dict:
    ready(cx)
    sc, cfg_f, spec_f, phi_f, r_f = pilot_reference(cx)
    store = tune.Store(cx.root / "fits" / "pilot")
    st = HybridStudy(cx, sc._replace(store=store), cx.gpu)
    cfg = m5.Config("M52F", k=0, eF=cfg_f.eF, eS=cfg_f.eS, eR=cfg_f.eR)
    phi, r = st.final(m5_d.Family("M52F", "from_lr3", st.from_lr3, None, 0.0), cfg)
    out = {"pilot": {"games": len(sc.s.base.data.train.y), "games_sha": sc.s.games_sha, "factorized": m5_d.fit_summary(r_f), "lr3": sc.ref.key},
           "convex": m5_d.fit_summary(r), "config": m5.config_key(cfg)}
    out["verify"] = st.verify(cfg, phi, r, "[pilot] convex M5.2F", certify=True, allow_cap=False)
    st.release()
    eq = equivalence(sc.s, st.spec(cfg), phi, spec_f, phi_f, "solver gate at the pilot's penalties")
    cx.hard.extend(eq["checks"])
    out["equivalence"] = eq
    cx.log(f"solver gate: gap {eq['gap_per_game']:.2e} per game, convex {r['passes']:.0f} passes against {r_f['passes']:.0f}, "
           f"largest probability difference {eq['prediction']['max_probability_difference']:.2e}")
    ct = control_study(cx, sc, True, "pilot_control")
    cfg_c, phi_c, r_c = control_selected(ct, cfg_f.eS)
    checks = control_checks(ct, cfg_c, phi_c, r_c, "[pilot] control")
    cx.hard.extend(checks)
    ct.release()
    thetas = {"LR3": sc.ref.theta, "control": lowrank.theta(ct.spec(cfg_c), phi_c), "M5.2F": lowrank.theta(st.spec(cfg), phi)}
    out["control"] = {"selected": m5.config_key(cfg_c), "steps": ct.steps, "flags": ct.flags, "checks": checks, "fit": m5_d.fit_summary(r_c),
                      "fits": [m5_d.fit_summary(ct.record(control_family(ct, cfg_f.eS), c)) for c in ct.done["M52"]]}
    out["paired"] = paired(cx, sc.s, thetas, (("M5.2F", "LR3"), ("control", "LR3"), ("M5.2F", "control")))
    for k, e in out["paired"]["raw"].items():
        cx.log(f"500k {k}: {1e3 * e['value']:+.3f} [{1e3 * e['low']:+.3f}, {1e3 * e['high']:+.3f}] x 1e-3")
    return m5_d._plain(out)


def stage_penalty(cx) -> dict:
    ready(cx)
    st = full_study(cx)
    out = penalty(cx, st, verify=True)
    lam = np.asarray(st.sc.s.base.pen["group_lambda"])
    pool = 1 / (16 * np.asarray(pooled.tau2(st.sc.s.base.counts, q14.EB_PRIOR)))
    mu = np.asarray(out["mu_eb"])
    rows = [{"group": group_name(g), "mu_eb": mu[g], "pooled_eb": pool[g], "lambda_eb": lam[g], "mu_over_pooled": mu[g] / pool[g],
             "share": out["share"][g]} for g in range(len(GROUPS))]
    return m5_d._plain({**out, "groups": rows, "median_mu_over_pooled": float(np.median(mu / pool))})


def stage_tune(cx) -> dict:
    ready(cx)
    st = full_study(cx)
    with st.replaying():
        penalty(cx, st)
    fam = st.hybrid_family()
    first = st.record(fam, START)
    lr3 = st.sc.lr3.get("validation_recomputed") or tune.validate(st.sc.s.base, "LR3", st.sc.ref.theta)
    cx.log(f"MILESTONE first full-scale hybrid {m5.config_key(START)}: validation {first['validation']:.8f}, LR3 {lr3:.8f}, "
           f"difference {1e3 * (lr3 - first['validation']):+.4f} x 1e-3 (uncalibrated, untuned)")
    st.selected()
    cfg, phi, r = st.settled(st.selected)
    fam = st.hybrid_family()
    cx.log(f"MILESTONE tuned hybrid {m5.config_key(cfg)}: validation {r['validation']:.8f}, difference to LR3 "
           f"{1e3 * (lr3 - r['validation']):+.4f} x 1e-3 (uncalibrated)")
    spec = st.spec(cfg)
    out = {"probe": st.probe_summary(fam, START), "selected": m5.config_key(cfg), "steps": st.steps, "flags": st.flags,
           "configurations": len(st.done["M52F"]), "fits": [m5_d.fit_summary(st.record(fam, c)) for c in st.done["M52F"]],
           "final": m5_d.fit_summary(r), "lr3_validation": lr3, "first": m5_d.fit_summary(first),
           "penalties": {"strength_lambda": spec.strength_lambda, "gamma": spec.gamma, "mu": spec.mu, "tau": spec.gamma / spec.mu},
           "ranks": {group_name(g): int(k) for g, k in enumerate(lowrank.ranks(spec, phi))}}
    out["verify"] = st.verify(cfg, phi, r, "[full] selected M5.2F, convex form", certify=True, allow_cap=False)
    return m5_d._plain(out)


def stage_control(cx) -> dict:
    ready(cx)
    st = full_study(cx)
    with st.replaying():
        penalty(cx, st)
        sel = st.select()
    st.release()
    ct = control_study(cx, st.sc, True, "control")
    control_selected(ct, sel.eS)
    cfg, phi, r = ct.settled(lambda: control_selected(ct, sel.eS))
    fam = control_family(ct, sel.eS)
    checks = control_checks(ct, cfg, phi, r, "[full] control")
    cx.hard.extend(checks)
    out = {"probe": ct.probe_summary(fam, control_cfg(sel.eS, CONTROL_ER[1])), "selected": m5.config_key(cfg), "steps": ct.steps, "flags": ct.flags,
           "fits": [m5_d.fit_summary(ct.record(fam, c)) for c in ct.done["M52"]], "final": m5_d.fit_summary(r), "checks": checks,
           "ridge": ct.spec(cfg).mu}
    out["verify"] = ct.verify(cfg, phi, r, "[full] control", certify=False, allow_cap=False)
    ct.release()
    return m5_d._plain(out)


def halves(cx, st: HybridStudy, verify: bool = False) -> Iterator[tuple[str, HybridStudy, np.ndarray, dict]]:
    """(side, study, phi, record) of the selected hybrid on each half fold in turn, from the half's LR3, at the full
    scope's mu^EB and lambda^EB. One half's games are in memory at a time if the caller drops each study before the next."""
    pen = penalty(cx, st)
    cfg = st.select()
    st.release()
    for side in ("A", "B"):
        hs = HybridStudy(cx, half_scope(cx, st.sc, side), cx.gpu, st.compute)
        hs.with_mu(np.asarray(pen["mu_eb"]), {"rule": pen["rule"], "source": "the full scope's"})
        phi, r = hs.final(m5_d.Family("M52F", "from_lr3", hs.from_lr3, None, 0.0), cfg)
        if st.compute and verify:
            hs.verify(cfg, phi, r, f"[{hs.sc.name}] half-fold M5.2F", certify=False, allow_cap=False)
        hs.release()
        yield side, hs, phi, r
        hs = phi = r = None


def stage_halves(cx) -> dict:
    ready(cx)
    st = full_study(cx)
    with st.replaying():
        penalty(cx, st)
        cfg = st.select()
    return m5_d._plain({"config": m5.config_key(cfg), "half_key": hex(m5_d.HALF_KEY),
                        "halves": {side: {"games": len(hs.sc.s.base.data.train.y), "fit": m5_d.fit_summary(r)}
                                   for side, hs, _, r in halves(cx, st, verify=True)}})


def stage_crosscheck(cx) -> dict:
    ready(cx)
    st = full_study(cx)
    with st.replaying():
        penalty(cx, st)
        cfg, phi, r = st.selected()
    cfg_f = cfg._replace(k=cross_cap(lowrank.ranks(st.spec(cfg), phi)))
    fam = m5_d.Family("M52F", "from_lr3", st.from_lr3, None, 0.0)
    phi_f, r_f = st.final(fam, cfg_f, f"random{CROSS_SEED}", lambda: m5.random_start(st.spec(cfg_f), st.sc.ref, CROSS_SEED))
    out = {"config": m5.config_key(cfg_f), "fit": m5_d.fit_summary(r_f), "convex": m5_d.fit_summary(r)}
    out["verify"] = st.verify(cfg_f, phi_f, r_f, "[full] factorized M5.2F, random start", certify=True, allow_cap=False)
    st.release()
    eq = equivalence(st.sc.s, st.spec(cfg), phi, st.spec(cfg_f), phi_f, "full-scale cross-check")
    cx.hard.extend(eq["checks"])
    out["equivalence"] = eq
    return m5_d._plain(out)


def _later(name: str) -> Callable:
    def runner(cx) -> dict:
        from scripts.q1_4 import m5_t_eval
        return getattr(m5_t_eval, name)(cx)
    return runner


RUNNERS = {"t_gates": stage_gates, "t_penalty": stage_penalty, "t_tune": stage_tune, "t_control": stage_control, "t_halves": stage_halves,
           "t_evaluate": _later("stage_evaluate"), "t_residuals": _later("stage_residuals"), "t_export": _later("stage_export"),
           "t_crosscheck": stage_crosscheck}
