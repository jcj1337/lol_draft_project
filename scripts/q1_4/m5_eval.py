"""Checkpoint D's evaluation on the validation fold (docs/research/Q1.4_M5.md §3.6 item 4, §7.2, §7.5, §7.6, §8.1, §8.3;
M5.3's predictive analyses R6 to R8). No test-fold outcome is read: scripts.q1_4.logistic.load never reads one.

Every model is scored from its stored fit; nothing is refitted except the counting controls, which are closed-form and
tuned on validation as in Q1.4. The comparators: the side-and-server baseline, count_strength, count_pairs and the pooled
control, LR3, M5.0's weighted compression of LR3 at k = 8 with and without its strength refit (full scale only), M5.1,
M5.2 (H-C) and M5.2F (H-F) as selected, M5.2 and M5.2F with R or L set to zero (R6), and a calibrated variant of each
fitted family: the slope of its draft part, cross-fitted between two halves of the validation games, the same procedure
for every family, so calibrated comparisons are fair. The in-sample slope is reported as an optimistic diagnostic.

A paired comparison "A - B" is the mean over validation games of B's log loss minus A's, positive when A is better, with
the multiway player-clustered interval of src/evaluation.estimate (D-042). Readouts of H1.3, H1.8 and H1.9 and the
verdicts of HM4 to HM7 are validation readouts tuned on the same games: exploratory, with stage 1.5's single test look
giving the hypotheses' verdicts (§7.8).
"""
from __future__ import annotations

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_4 import evaluate as q14eval
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_d, m5_pilot, pooled, tune
from scripts.q1_4 import spectral as sp
from src import logistic, lowrank, splits
from src.evaluation import EPSILON, bonferroni_z, combine, estimate, mean, reliability, sigmoid, spread, subset_mean
from src.logistic import GROUPS

OPTIMISM_KEY = 0x0E7A1
CALIBRATION_KEY = 0x0E7A2
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
HISTOGRAM = np.linspace(0.0, 1.0, 51)
TOP_LANE_BINS = ((0, 0), (1, 99), (100, 999), (1_000, 9_999), (10_000, None))
FAMILY_LABEL = {"M51": "M5.1", "M52": "M5.2", "M52F": "M5.2F"}
PAIRS = (("M5.1", "LR3"), ("M5.2", "LR3"), ("M5.2F", "M5.1"), ("M5.2", "M5.1"), ("M5.2F", "LR3"), ("LR3", "pooled"),
         ("LR3", "count_pairs"), ("M5.1", "pooled"), ("M5.2", "pooled"), ("M5.1", "count_pairs"), ("M5.2", "count_pairs"),
         ("count_pairs", "count_strength"), ("weighted_k8", "LR3"), ("weighted_k8_refit", "LR3"),
         ("M5.2", "M5.2 (R = 0)"), ("M5.2", "M5.2 (L = 0)"), ("M5.2 (L = 0)", "LR3"), ("M5.2F", "M5.2F (R = 0)"),
         ("M5.2F (R = 0)", "M5.1"), ("M5.1 (calibrated)", "LR3 (calibrated)"), ("M5.2 (calibrated)", "LR3 (calibrated)"),
         ("M5.2F (calibrated)", "M5.1 (calibrated)"))
STRATA_PAIRS = (("M5.1", "LR3"), ("M5.2", "LR3"), ("M5.2F", "M5.1"))


def theta_parts(spec: lowrank.Spec, phi: np.ndarray, keep: str) -> np.ndarray:
    """theta(spec, phi) with every table replaced by L (keep "L") or by R (keep "R"), strengths unchanged (R6)."""
    L, R = lowrank.decompose(spec, phi)
    th = lowrank.theta(spec, phi)
    for g in range(len(GROUPS)):
        th = sp.put_table(spec.layout, th, g, L[g] if keep == "L" else R[g])
    return th


def distribution(q: np.ndarray) -> dict:
    """Quantiles and a 50-bin histogram of the predicted blue win probability."""
    counts, _ = np.histogram(q, HISTOGRAM)
    return {"quantiles": {f"{p:g}": float(np.quantile(q, p)) for p in QUANTILES}, "histogram_edges": HISTOGRAM.tolist(),
            "histogram": counts.tolist(), "mean": float(q.mean())}


def model_metrics(z: np.ndarray, base_loss: np.ndarray, data: q14.Data) -> dict:
    """Q1.4's metrics (evaluate.metrics: log loss, Delta with its interval, calibration intercept and slope, Brier, accuracy,
    AUC, Delta by patch) with the full spread (F_t at every tail and its bands), the distribution of q and the reliability
    curve."""
    va = data.validation
    m = q14eval.metrics(z, base_loss, va.y, data.player, va.patch, data.shape[0])
    q = sigmoid(z)
    sp_ = spread(q, va.y)
    m.update(spread={"sigma_q": sp_["sigma_q"], "a_q": sp_["a_q"], "f_t": {f"{t:g}": v for t, v in sp_["f_t"].items()},
                     "bands": sp_["bands"]}, distribution=distribution(q), reliability=reliability(q, va.y, 20))
    return m


def calibrated(z: np.ndarray, base: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """z with its draft part scaled by a slope fitted on the other half of the validation games (counting.calibrate, the
    counting controls' form), and the in-sample slope as an optimistic diagnostic."""
    n = len(y)
    half = splits.unit(np.arange(n), CALIBRATION_KEY) < 0.5
    h = z - base
    out = np.empty(n)
    slopes = {}
    for name, fit_on in (("fitted_on_A", half), ("fitted_on_B", ~half)):
        b = counting.calibrate(h[fit_on], base[fit_on], y[fit_on])
        out[~fit_on] = base[~fit_on] + b * h[~fit_on]
        slopes[name] = b
    slopes["in_sample"] = counting.calibrate(h, base, y)
    return out, slopes


def pair_counts(s: m5.Setup, champ: np.ndarray, patch: np.ndarray, chunk: int = 1 << 16) -> tuple[np.ndarray, np.ndarray]:
    """For each game, the median training count over its 45 pair cells and the training count of its top-lane cell, from
    the setup's column counts (training games only; no outcome is read, §7.6)."""
    layout, cc = s.base.layout, s.base.column_counts
    blocks = ("lane", "cross_role", "ally")
    top_term = int(np.flatnonzero((logistic.TERM_GROUP >= 0) & (logistic.TERM_BLOCK != "strength"))[0])
    active = np.flatnonzero(np.isin(logistic.TERM_BLOCK, blocks))
    top_col = int(np.flatnonzero(active == top_term)[0])
    med, top = np.empty(len(patch)), np.empty(len(patch))
    for start in range(0, len(patch), chunk):
        cols, _ = logistic.encode(layout, champ[start:start + chunk], patch[start:start + chunk], blocks)
        n = cc[cols]
        med[start:start + chunk] = np.median(n, axis=1)
        top[start:start + chunk] = n[:, top_col]
    return med, top


def strata(s: m5.Setup, data: q14.Data, loss: dict) -> dict:
    """§7.6 and R7: paired differences per support stratum, by quartile of the median pair-cell count and by the top-lane
    cell's count, with Bonferroni-corrected simultaneous intervals across each definition's bins; and HM5."""
    va = data.validation
    med, top = pair_counts(s, va.champ, va.patch)
    edges = np.quantile(med, [0.25, 0.5, 0.75])
    quart = np.searchsorted(edges, med, side="right")
    bins_top = [(top >= lo) & ((top <= hi) if hi is not None else True) for lo, hi in TOP_LANE_BINS]
    out = {"median_quartile_edges": edges.tolist(), "definitions": {}}
    for name, masks, labels in (("median_pair_count_quartile", [quart == i for i in range(4)], ["Q1", "Q2", "Q3", "Q4"]),
                                ("top_lane_count", bins_top, [f"{lo}" if hi == lo else f"{lo}+" if hi is None else f"{lo}-{hi}"
                                                              for lo, hi in TOP_LANE_BINS])):
        z = bonferroni_z(len(masks))
        rows = []
        for label, mask in zip(labels, masks):
            row = {"bin": label, "games": int(mask.sum())}
            for a, b in STRATA_PAIRS:
                if a in loss and b in loss:
                    row[f"{a} - {b}"] = None
                    if mask.any():
                        e = estimate(subset_mean(loss[b] - loss[a], mask), data.player)
                        row[f"{a} - {b}"] = {"value": e.value, "se": e.se, "low": e.value - z * e.se, "high": e.value + z * e.se}
            rows.append(row)
        out["definitions"][name] = {"bonferroni_z": z, "bins": rows}
    low = (top >= 1) & (top <= 999)
    high = top >= 10_000
    hm5 = {}
    for a, b, sign, label in (("M5.2", "LR3", 1.0, "M5.2 - LR3: 1-999 minus 10,000+"), ("M5.2F", "M5.1", -1.0, "M5.2F - M5.1: 10,000+ minus 1-999")):
        if a in loss and b in loss and low.any() and high.any():
            d = loss[b] - loss[a]
            diff = combine((sign, subset_mean(d, low)), (-sign, subset_mean(d, high)))
            hm5[label] = est(diff, data.player)
    if len(hm5) == 2:
        vals = list(hm5.values())
        verdict = ("supported" if all(v["low"] > 0 for v in vals) else "refuted" if any(v["high"] < 0 for v in vals)
                   else "unresolved")
        hm5["verdict"] = verdict
    else:
        hm5["verdict"] = "not computable: the 1-999 or the 10,000+ top-lane bin has no validation games"
    hm5["rule"] = "both bin differences above zero (refuted if either is below zero)"
    out["hm5"] = hm5
    return out


def optimism(st: m5_d.Study, data: q14.Data, families: dict) -> dict:
    """§3.6 item 4 (Q1.4 R14): each family's configuration selected on one half of the validation games and scored on
    the other, against selection on the whole fold, from the per-game losses of every tuning fit the replay touched."""
    va = data.validation
    half = splits.unit(np.arange(len(va.y)), OPTIMISM_KEY) < 0.5
    out = {}
    for fam_name, fam in families.items():
        cfgs = st.done.get(fam_name, [])
        if len(cfgs) < 2:
            continue
        keys, means = [], {"all": [], "A": [], "B": []}
        for c in cfgs:
            r = st.record(fam, c)
            loss = nll(tune.validation_logits(st.sc.s.base, "LR3", lowrank.theta(st.spec(c), st.sc.store.theta(r["key"]))), va.y)
            keys.append(m5.config_key(c))
            for part, mask in (("all", slice(None)), ("A", half), ("B", ~half)):
                means[part].append(float(loss[mask].mean()))
            del loss
        mean_on = {part: np.array(v) for part, v in means.items()}
        sel = {part: keys[int(np.argmin(v))] for part, v in mean_on.items()}
        i = {part: keys.index(k) for part, k in sel.items()}
        other = {"A": "B", "B": "A"}
        out_of_half = {p: float(mean_on[other[p]][i[p]] - mean_on[other[p]][i["all"]]) for p in ("A", "B")}
        in_vs_out = {p: float((mean_on[other[p]][i[p]] - mean_on[p][i[p]]) - (mean_on[other[p]][i["all"]] - mean_on[p][i["all"]]))
                     for p in ("A", "B")}
        out[FAMILY_LABEL[fam_name]] = {"configurations": len(keys), "selected": sel, "agree": len(set(sel.values())) == 1,
                                       "cost_of_half_selection": out_of_half, "optimism": in_vs_out,
                                       "optimism_mean": float(np.mean(list(in_vs_out.values())))}
    return out


def readout(e: dict, kind: str) -> dict:
    """H1.3, H1.8 and H1.9 read on validation by their accepted criteria (§8.1, §8.2): exploratory readouts, not verdicts."""
    lo, hi, v = e["low"], e["high"], e["value"]
    if kind == "h13_500k":
        verdict = "supported" if v >= EPSILON and lo > 0 else "refuted" if hi < EPSILON else "unresolved"
        rule = "point at least epsilon with the interval above zero; refuted if the whole interval is below epsilon"
    elif kind == "h13_nmax":
        verdict = "supported" if lo > -EPSILON else "refuted" if hi < -EPSILON else "unresolved"
        rule = "interval above -epsilon; refuted if below -epsilon"
    else:
        verdict = "supported" if lo >= EPSILON else "refuted" if hi < EPSILON else "unresolved"
        rule = "lower bound at least epsilon; refuted if the upper bound is below epsilon"
    return {"estimate": e, "readout": verdict, "rule": rule, "epsilon": EPSILON,
            "status": "validation readout of a model tuned on these games; the verdict is stage 1.5's test look"}


def hm4(e: dict) -> dict:
    lo, hi = e["low"], e["high"]
    verdict = "supported" if -EPSILON < lo and hi < EPSILON else "refuted" if lo > EPSILON or hi < -EPSILON else "unresolved"
    return {"estimate": e, "verdict": verdict, "rule": "interval of M5.1 - LR3 inside (-epsilon, epsilon)"}


def train_loss(s: m5.Setup, theta: np.ndarray) -> float:
    """Mean training log loss of an LR3-shaped theta on the setup's games, no penalty."""
    problem = tune.problem(s.base, "LR3", m5.SELECTED)._replace(penalty=np.zeros(s.base.layout.size))
    return logistic.loss_grad(problem, theta, s.base.threads)[0] / len(problem.y)


def dof(spec: lowrank.Spec, phi: np.ndarray, seen: np.ndarray) -> int:
    """An approximate count of free parameters at the fitted ranks: strengths plus, per table, r (m + n - r) for a rank-r
    bipartite block of m x n seen champions and r/2 (2m - r - 1) for an antisymmetric lane block of rank r."""
    total = spec.layout.strength_size
    for g, r in enumerate(lowrank.ranks(spec, phi)):
        a, b, _ = GROUPS[g]
        m, n = int(seen[a].sum()), int(seen[b].sum())
        total += int(r // 2 * (2 * m - r - 1)) if lowrank.is_lane(g) else int(r * (m + n - r))
    return total


def costs(touched: dict) -> dict:
    """Fits, passes and seconds per family and device, from the records the replay touched."""
    out = {}
    for r in touched.values():
        fam = (r.get("config") or r.get("key", "")).split("_")[0]
        d = out.setdefault(fam, {"fits": 0, "passes": 0.0, "seconds": 0.0, "devices": []})
        d["fits"] += 1
        d["passes"] += float(r.get("passes") or 0)
        d["seconds"] += float(r.get("seconds") or 0)
        if r.get("device") not in d["devices"]:
            d["devices"].append(r.get("device"))
    return out


def counting_controls(b: tune.Setup, smoke: bool) -> tuple[dict, dict, dict]:
    """The three counting controls tuned on validation with their slopes (evaluate.counting_logits). On a smoke run's few
    thousand synthetic games a control's slope iteration can diverge (draft parts of many log-odds); such a control is
    recorded as not computable there. In a real run any failure propagates."""
    va = b.data.validation
    fits = {"count_strength": lambda: counting.tune(b.counts, False, *va, q14.PRIORS)[0],
            "count_pairs": lambda: counting.tune(b.counts, True, *va, q14.PRIORS)[0],
            "pooled": lambda: pooled.tune(b.counts, *va, q14.PRIORS)[0]}
    family = {"count_strength": q14.S, "count_pairs": q14.SP, "pooled": q14.POOLED}
    z, models, skipped = {}, {}, {}
    for name, fit in fits.items():
        try:
            models[name] = fit()
        except (ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError) as e:
            if not smoke:
                raise
            skipped[name] = f"not computable on the smoke subsample: {type(e).__name__}"
            continue
        z[name] = q14.family_logit(family[name], models[name], va.champ, va.patch, va.platform)
    return z, models, skipped


def evaluate(cx, st: m5_d.Study, references: bool) -> dict:
    """Every comparator's metrics, the paired comparisons, the calibrated comparisons, the strata, selection optimism,
    H1.3/H1.8/H1.9 readouts, HM4 to HM7, training losses, parameter counts and compute (module docstring)."""
    s, data = st.sc.s, cx.data
    b, va = s.base, data.validation
    base = b.counts.alpha[va.platform]
    base_loss = nll(base, va.y)
    z, cmodels, skipped = counting_controls(b, smoke=cx.args.smoke)
    thetas = {"LR3": st.sc.ref.theta}
    cfg51, phi51, r51 = st.m51_chosen()
    cfg_c, phi_c, r_c = st.hc_final()
    sd_f = st.hf_seeds()
    phi_f, r_f = sd_f["_chosen"]
    cfg_f = st.hf_select()
    spec51, spec_c, spec_f = st.spec(cfg51), st.spec(cfg_c), st.spec(cfg_f)
    thetas.update({"M5.1": lowrank.theta(spec51, phi51), "M5.2": lowrank.theta(spec_c, phi_c), "M5.2F": lowrank.theta(spec_f, phi_f),
                   "M5.2 (R = 0)": theta_parts(spec_c, phi_c, "L"), "M5.2 (L = 0)": theta_parts(spec_c, phi_c, "R"),
                   "M5.2F (R = 0)": theta_parts(spec_f, phi_f, "L"), "M5.2F (L = 0)": theta_parts(spec_f, phi_f, "R")})
    refs = {}
    if references:
        th_w = m5_pilot.weighted_theta(b.layout, st.sc.ref.theta, s.seen, np.load(cx.args.out / "m5" / "artifacts" / "weighted_blocks.npz"))
        thetas["weighted_k8"] = th_w
        refit = tune.Store(cx.args.out / "m5" / "fits")
        key = f"strength_refit_weighted_k{m5_pilot.K}"
        if refit.record(key) is not None:
            offset = logistic.logits(b.layout, m5_pilot.INTERACTIONS, th_w, va.champ, va.patch, base, b.threads)
            z["weighted_k8_refit"] = logistic.logits(b.layout, ("strength",), refit.theta(key), va.champ, va.patch, offset, b.threads)
            refs["weighted_k8_refit"] = key
    metrics, loss, slopes = {}, {"baseline": base_loss}, {}

    def score(name: str, zz: np.ndarray) -> None:
        metrics[name] = model_metrics(zz, base_loss, data)
        loss[name] = nll(zz, va.y)

    for name, zz in list(z.items()):
        score(name, zz)
        del z[name]
    for name in list(thetas):
        zz = tune.validation_logits(b, "LR3", thetas[name])
        score(name, zz)
        if name in ("LR3", "M5.1", "M5.2", "M5.2F"):
            zc, slopes[name] = calibrated(zz, base, va.y)
            score(f"{name} (calibrated)", zc)
            del zc
        del zz
        if name not in ("LR3", "M5.1", "M5.2", "M5.2F"):
            del thetas[name]
    hard = []
    for name, r in (("M5.1", r51), ("M5.2", r_c), ("M5.2F", r_f)):
        d = abs(float(loss[name].mean()) - r["validation"])
        hard.append(m5.check(f"[{st.sc.name}] {name}: rescored validation loss equals its fit record", d, "at most 1e-12", ok=d <= 1e-12))
    cx.hard.extend(hard)
    metrics["baseline"] = {"validation_log_loss": float(base_loss.mean())}
    paired = {f"{a} - {bb}": est(mean(loss[bb] - loss[a]), data.player) for a, bb in PAIRS if a in loss and bb in loss}
    res = m5_d.residual(cx, st)
    seeds51 = st.m51_seeds()
    v = seeds51["validation_spread"]
    forecasts = {"HM4": hm4(paired["M5.1 - LR3"]),
                 "HM6": {"validation_spread": v, "verdict": "supported" if v <= m5_d.HM6_SUPPORT else "refuted" if v > m5_d.HM6_REFUTE else "unresolved",
                         "rule": "spectral and three random starts within 1e-6 (refuted above 1e-5)"},
                 "HM7": res["hm7"]}
    st_ = strata(s, data, loss)
    forecasts["HM5"] = st_["hm5"]
    scale = st.sc.name
    readouts = ({"H1.3 (500k part)": readout(paired["M5.1 - LR3"], "h13_500k"), "H1.8 at 500k": readout(paired["M5.2 - LR3"], "h18")}
                if scale == "pilot" else
                {"H1.3 (n_max part)": readout(paired["M5.1 - LR3"], "h13_nmax"), "H1.8": readout(paired["M5.2 - LR3"], "h18"),
                 "H1.9": readout(paired["M5.2F - M5.1"], "h19")})
    families = {"M51": st.m51_family(), "M52": st.hc_family(), "M52F": st.hf_family()}
    params = {"LR3": {"parameters": int(b.layout.size)},
              "M5.1": {"parameters": int(lowrank.size(spec51)), "approximate_free": dof(spec51, phi51, s.seen), "k": cfg51.k,
                       "ranks": lowrank.ranks(spec51, phi51).tolist()},
              "M5.2": {"parameters": int(lowrank.size(spec_c)), "ranks": lowrank.ranks(spec_c, phi_c).tolist()},
              "M5.2F": {"parameters": int(lowrank.size(spec_f)), "k": cfg_f.k, "ranks": lowrank.ranks(spec_f, phi_f).tolist()}}
    training = {name: train_loss(s, thetas[name]) for name in ("LR3", "M5.1", "M5.2", "M5.2F")}
    return m5_d._plain({
        "scope": scale, "train_games": len(b.data.train.y), "validation_games": len(va.y), "epsilon": EPSILON,
        "selected": {"M5.1": m5.config_key(cfg51), "M5.1_start": seeds51["chosen"], "M5.2": m5.config_key(cfg_c),
                     "M5.2F": m5.config_key(cfg_f), "M5.2F_start": sd_f["chosen"], "LR3": st.sc.ref.key},
        "counting_priors": {k: float(m.prior) for k, m in cmodels.items()}, "counting_skipped": skipped, "references": refs,
        "models": metrics, "paired": paired, "calibration_slopes": slopes, "strata": st_, "optimism": optimism(st, data, families),
        "readouts": readouts, "forecasts": forecasts, "training_log_loss": training,
        "validation_log_loss": {k: float(v.mean()) for k, v in loss.items()}, "parameters": params,
        "compute": costs(st.touched), "hard": hard})
