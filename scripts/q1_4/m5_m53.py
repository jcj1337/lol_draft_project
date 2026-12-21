"""M5.3 at checkpoint D: residual analysis and the comparison of five residual definitions (docs/research/Q1.4_M5.md §5.7,
§6.1 to §6.4, C1.7; D-096, D-105). It reads stored fits only, through a replay of the full scope (scripts.q1_4.m5_d)
with compute False, and fits nothing. The analyses are scripts.q1_4.m5_residuals'; this module builds their inputs.

Every residual is compared in one gauge: the table's centred block, Pi_a T Pi_b^T (lowrank.centre), minus its shared
part, so main effects never count as residual. For group g with k coordinates (rank 2k for a lane):
    R-svd   Pi(beta_LR3) - its rank-k SVD truncation (M5.0 D5)
    R-w     Pi(beta_LR3 - M_w), M_w the weighted main effects plus rank-k term of M5.0 D2 (weights: training games)
    R-diff  Pi(beta_LR3) - L of the selected M5.1
    R-HC    Pi(R) of the selected M5.2 (H-C), R = beta - SVT_tau(Pi beta)
    R-HF    Pi(R) of the selected M5.2F
The approximate standard error of a cell is 1/sqrt(n/4 + mu_g) for the hybrids and 1/sqrt(n/4 + lambda_g) with LR3's
selected group penalty for the others (C1.7). Magnitudes differ across definitions by construction (the hybrids shrink
R by mu), so agreement uses signs, ranks and z-scores. No residual identifies a game mechanic; readings are speculative.
"""
from __future__ import annotations

import numpy as np

from scripts.q1_4 import m5, m5_d, m5_residuals as mr, svd, tune
from scripts.q1_4 import spectral as sp
from src import dataset, lowrank
from src.logistic import GROUP_BLOCK, GROUPS

MIN_GAMES = (1_000, 10_000)
STABILITY_KS = (8, 16)
ROLE = {"top": 0, "jungle": 1, "mid": 2, "adc": 3, "support": 4}
EXAMPLES = (("Xayah with Rakan", "adc", "support", False, "Xayah", "Rakan"),
            ("Lucian with Nami", "adc", "support", False, "Lucian", "Nami"),
            ("Kog'Maw with Lulu", "adc", "support", False, "Kog'Maw", "Lulu"),
            ("Irelia vs Yone (mid lane)", "mid", "mid", True, "Irelia", "Yone"),
            ("Renekton vs Ambessa (top lane)", "top", "top", True, "Renekton", "Ambessa"),
            ("Tristana vs Leona (adc vs support)", "adc", "support", True, "Tristana", "Leona"),
            ("Garen vs Camille (top lane)", "top", "top", True, "Garen", "Camille"),
            ("Kalista with Taric", "adc", "support", False, "Kalista", "Taric"),
            ("Malphite vs Sylas (top lane)", "top", "top", True, "Malphite", "Sylas"),
            ("Malphite vs Sylas (mid lane)", "mid", "mid", True, "Malphite", "Sylas"),
            ("Lucian with Yuumi", "adc", "support", False, "Lucian", "Yuumi"),
            ("Jhin with Yuumi", "adc", "support", False, "Jhin", "Yuumi"),
            ("Sivir vs Blitzcrank", "adc", "support", True, "Sivir", "Blitzcrank"),
            ("Jinx with Braum", "adc", "support", False, "Jinx", "Braum"),
            ("Kai'Sa vs Jhin (adc lane)", "adc", "adc", True, "Kai'Sa", "Jhin"),
            ("Jax vs Garen (top lane)", "top", "top", True, "Jax", "Garen"),
            ("Katarina vs Yasuo (mid lane)", "mid", "mid", True, "Katarina", "Yasuo"))


def group_of(a: int, b: int, enemy: bool) -> int:
    return GROUPS.index((a, b, enemy))


def group_name(g: int) -> str:
    names = {v: k for k, v in ROLE.items()}
    a, b, enemy = GROUPS[g]
    return f"{names[a]} lane" if a == b else f"{names[a]} vs enemy {names[b]}" if enemy else f"{names[a]} with {names[b]}"


def centred(spec: lowrank.Spec, tables: np.ndarray) -> np.ndarray:
    return np.stack([lowrank.centre(spec, g, tables[g]) for g in range(len(GROUPS))])


def lr3_tables(layout, theta: np.ndarray) -> np.ndarray:
    return np.stack([sp.table(layout, theta, g) for g in range(len(GROUPS))])


def svd_residual(C: np.ndarray, seen: np.ndarray, k: int) -> np.ndarray:
    """C minus its rank-k (lane 2k) SVD truncation on each group's seen block."""
    out = np.zeros_like(C)
    for g in range(len(GROUPS)):
        rows, cols = sp.block(g, seen)
        U, s, Vt = sp.svd(C[g][np.ix_(rows, cols)])
        out[g][np.ix_(rows, cols)] = C[g][np.ix_(rows, cols)] - sp.truncate(U, s, Vt, 2 * k if sp.is_lane(g) else k)
    return out


def weighted_residual(spec: lowrank.Spec, T: np.ndarray, seen: np.ndarray, k: int, blocks=None, W=None) -> np.ndarray:
    """Pi(beta - M_w): M_w from M5.0's stored blocks (blocks, the full fold) or computed with weights W (a half)."""
    out = np.zeros_like(T)
    for g in range(len(GROUPS)):
        rows, cols = sp.block(g, seen)
        ix = np.ix_(rows, cols)
        if blocks is not None:
            M = blocks[f"g{g}_k{k}"]
        else:
            M = sp.weighted_approx(T[g][ix], W[g][ix], k, sp.is_lane(g))["M"]
        D = np.zeros_like(T[g])
        D[ix] = T[g][ix] - M
        out[g] = lowrank.centre(spec, g, D)
    return out


def standard_errors(n: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    return 1.0 / np.sqrt(n / 4 + penalty[:, None, None])


def cells(names: list[str]) -> list[dict]:
    code = {nm: i for i, nm in enumerate(names)}
    out = []
    for label, ra, rb, enemy, x, y in EXAMPLES:
        if x in code and y in code:
            a, b = ROLE[ra], ROLE[rb]
            out.append({"label": label, "g": group_of(a, b, enemy), "x": code[x], "y": code[y]})
    return out


def analyse(cx, st: m5_d.Study) -> dict:
    """§6.2's protocol R1 to R5 and R9 to R11, with §5.7's stability, on the full scope's stored fits. R6 to R8 are
    predictive and live in the evaluation (scripts.q1_4.m5_eval)."""
    s = st.sc.s
    layout, seen = s.base.layout, s.seen
    names = [svd.display(c[1]) for c in dataset.codes(cx.args.root)["champion"]]
    n = np.stack([sp.cell_counts(layout, s.base.column_counts, g) for g in range(len(GROUPS))]).astype(np.float64)
    cfg51, phi51, _ = st.m51_chosen()
    cfg_c, phi_c, _ = st.hc_final()
    cfg_f = st.hf_select()
    phi_f, _ = st.hf_seeds()["_chosen"]
    spec51, spec_c, spec_f = st.spec(cfg51), st.spec(cfg_c), st.spec(cfg_f)
    exps = st.sc.lr3.get("exps", m5.SELECTED)
    lam = np.array([2.0 ** exps[m5.BLOCK_CLASS[b]] for b in GROUP_BLOCK]) * np.asarray(s.base.pen["group_lambda"])
    T3 = lr3_tables(layout, st.sc.ref.theta)
    C3 = centred(spec51, T3)
    k = cfg51.k
    blocks = None if cx.args.smoke else np.load(cx.args.out / "m5" / "artifacts" / "weighted_blocks.npz")
    L51 = lowrank.decompose(spec51, phi51)[0]
    Lc, Rc = lowrank.decompose(spec_c, phi_c)
    Lf, Rf = lowrank.decompose(spec_f, phi_f)
    W = None if blocks is not None else n
    defs = {"R-svd": svd_residual(C3, seen, k), "R-w": weighted_residual(spec51, T3, seen, k, blocks, W),
            "R-diff": C3 - L51, "R-HC": centred(spec_c, Rc), "R-HF": centred(spec_f, Rf)}
    se = {"R-svd": standard_errors(n, lam), "R-w": standard_errors(n, lam), "R-diff": standard_errors(n, lam),
          "R-HC": standard_errors(n, spec_c.mu), "R-HF": standard_errors(n, spec_f.mu)}
    shared = {"R-svd": C3 - defs["R-svd"], "R-diff": L51, "R-HC": Lc, "R-HF": Lf}

    halves = m5_d.halves_hybrid(cx, st)
    half_defs = {}
    for side, h in halves.items():
        hs = h["study"]
        hn = np.stack([sp.cell_counts(layout, hs.sc.s.base.column_counts, g) for g in range(len(GROUPS))]).astype(np.float64)
        T3h = lr3_tables(layout, hs.sc.ref.theta)
        C3h = centred(spec51, T3h)
        L51h = lowrank.decompose(hs.spec(cfg51), h["m51"][0])[0]
        half_defs[side] = {"R-svd": svd_residual(C3h, seen, k), "R-w": weighted_residual(spec51, T3h, seen, k, None, hn),
                           "R-diff": C3h - L51h, "R-HC": centred(spec_c, lowrank.decompose(hs.spec(cfg_c), h["hc"][0])[1]),
                           "R-HF": centred(spec_f, lowrank.decompose(hs.spec(cfg_f), h["hf"][0])[1])}
    pairs = {name: (half_defs["A"][name], half_defs["B"][name]) for name in defs}

    stab = {}
    for kk in STABILITY_KS:
        stab[f"R-svd k={kk}"] = svd_residual(C3, seen, kk)
        if blocks is not None and f"g0_k{kk}" in blocks.files:
            stab[f"R-w k={kk}"] = weighted_residual(spec51, T3, seen, kk, blocks)
    fam51, fam_c, fam_f = st.m51_family(), st.hc_family(), st.hf_family()
    for c in st.done.get("M51", []):
        if c.k == 16 and c.eF == m5_d.M51_EF and c.eS == 0 and c != cfg51:
            r = st.record(fam51, c)
            stab["R-diff k=16 (sweep fit)"] = C3 - lowrank.decompose(st.spec(c), st.sc.store.theta(r["key"]))[0]
    for c in st.done.get("M52", []):
        if c != cfg_c and c.eR == cfg_c.eR and abs(c.eT - cfg_c.eT) == 1 or c != cfg_c and c.eT == cfg_c.eT and abs(c.eR - cfg_c.eR) == 1:
            r = st.record(fam_c, c)
            stab[f"R-HC {m5.config_key(c)}"] = centred(spec_c, lowrank.decompose(st.spec(c), st.sc.store.theta(r["key"]))[1])
    for c in st.done.get("M52F", []):
        if c != cfg_f and abs(c.eR - cfg_f.eR) == 1:
            r = st.record(fam_f, c)
            stab[f"R-HF {m5.config_key(c)}"] = centred(spec_f, lowrank.decompose(st.spec(c), st.sc.store.theta(r["key"]))[1])
    seeds_f = st.hf_seeds()
    for name in seeds_f["runs"]:
        if name != seeds_f["chosen"]:
            hit = st.stored(cfg_f, "from_m51" if name == "from_m51" else name, None)
            if hit is not None:
                stab[f"R-HF start {name}"] = centred(spec_f, lowrank.decompose(spec_f, hit[0])[1])

    subspace = {}
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        r = 2 * k if lane else k
        subspace[g] = {"M5.1 halves": mr.subspace_cos2(lowrank.decompose(halves["A"]["study"].spec(cfg51), halves["A"]["m51"][0])[0][g],
                                                       lowrank.decompose(halves["B"]["study"].spec(cfg51), halves["B"]["m51"][0])[0][g], r, lane),
                       "M5.1 vs M5.2F": mr.subspace_cos2(L51[g], Lf[g], r, lane)}
    out = {"k": k, "selected": {"M5.1": m5.config_key(cfg51), "M5.2": m5.config_key(cfg_c), "M5.2F": m5.config_key(cfg_f)},
           "groups": [group_name(g) for g in range(len(GROUPS))], "by_min_games": {}}
    ex = cells(names)
    for min_games in MIN_GAMES:
        part = {"agreement": mr.agreement(defs, se, n, min_games),
                "examples": mr.examples(defs, se, n, ex, names, halves=pairs, min_games=min_games),
                "replication": {name: mr.replication(a, b, n, min_games) for name, (a, b) in pairs.items()},
                "top_cells": {name: mr.top_cells(R, n, se[name], names, min_games) for name, R in defs.items()},
                "discordant": mr.discordant(defs, se, n, names, min_games),
                "stability": mr.stability({**{"selected R-HC": defs["R-HC"], "selected R-HF": defs["R-HF"], "R-svd": defs["R-svd"],
                                              "R-w": defs["R-w"], "R-diff": defs["R-diff"]}, **stab}, n, min_games)}
        part["disagreements"] = {name: mr.disagreements(shared[name], R, n, names, min_games) for name, R in defs.items() if name in shared}
        out["by_min_games"][str(min_games)] = part
    out["distributions"] = {name: mr.distributions(R, shared.get(name, np.zeros_like(R)), n) for name, R in defs.items()}
    out["funnel"] = {name: mr.funnel(R, n) for name, R in defs.items()}
    out["shared_specific"] = {name: [{"label": c["label"], **row} for c, row in
                                     zip(ex, mr.shared_specific(shared[name], defs[name], [(c["g"], c["x"], c["y"]) for c in ex]))]
                              for name in shared}
    out["subspace"] = {str(g): v for g, v in subspace.items()}
    out["stability_variants"] = sorted(stab)
    out["limits"] = ("A residual is what one prior did not assign to shared structure (§2.7), not a property of the pair; "
                     "selection, counterpicks and player skill are not randomized and the dataset records no pick order; "
                     "every gameplay reading is speculative; results describe patches 16.19 to 16.23.")
    return m5_d._plain(out)
