"""Leakage checks for the pair-residual gain: (i) pair cells restricted to large n, (ii) train on
earlier patches, test on a later patch (patch-invariant pair tables)."""
import sys

import numpy as np

src = open(__file__.replace("followup_leak.py", "followups.py")).read()
exec(src.split("# ---- (a)")[0] + "# ---- (c)" + src.split("# ---- (c)")[1].split("yV = win[VAL]")[0])

def fit_minn(mask, m_s, groups, min_n):
    S, R, b0 = fit(mask, m_s, groups)
    if groups:
        for g in groups:
            a, b, enemy = g
            n, _ = pair_tab(mask, a, b, enemy)
            R[g] = np.where(n >= min_n, R[g], 0.0)
    return S, R, b0

yV = win[VAL].astype(float); yT = win[TEST].astype(float)
tr_idx = np.flatnonzero(TRAIN); rng.shuffle(tr_idx)
m4 = np.zeros(N, bool); m4[tr_idx[:4_000_000]] = True
base = win[m4].mean()
pr("== (i) within-patch split, 4M training games, pair cells restricted by minimum games")
S0, R0, b00 = fit(m4, 50, None)
zV = score(VAL, S0, R0, b00); s0 = fit_slope(zV, yV)
a = loss_terms(score(TEST, S0, R0, b00), yT, s0, base)
for min_n in (50, 1000, 5000):
    S, R, b0 = fit_minn(m4, 50, GROUPS, min_n)
    zV = score(VAL, S, R, b0); s = fit_slope(zV, yV)
    lt = loss_terms(score(TEST, S, R, b0), yT, s, base)
    d = lt - a
    pr(f"  min_n={min_n:5d}: strength {1000*a.mean():.2f}, +pairs {1000*lt.mean():.2f}, gain {1000*d.mean():+.2f}+-{1000*1.96*d.std()/np.sqrt(len(d)):.2f}")

pr("\n== (ii) cross-patch: train 16.19-16.21 pooled (one table), test 16.22 (val = random 15% of 16.22)")
pidx = {PATCHES[p]: p for p in PATCHES}
orig_patch = patch.copy()
tr = E & np.isin(orig_patch, [pidx["16.19"], pidx["16.20"], pidx["16.21"]])
tgt = E & (orig_patch == pidx["16.22"])
r2 = np.random.default_rng(7).random(N)
va = tgt & (r2 < 0.15); te = tgt & (r2 >= 0.15)
patch = np.zeros_like(orig_patch)
base = win[tr].mean()
res = {}
for vname, groups in (("strength", None), ("+lanes", GROUPS[:5]), ("+all 35", GROUPS)):
    best = None
    for m_s in (50, 200, 1000):
        S, R, b0 = fit(tr, m_s, groups)
        zv = score(va, S, R, b0); s = fit_slope(zv, win[va].astype(float))
        v = loss_terms(zv, win[va].astype(float), s, base).mean()
        if best is None or v > best[0]:
            best = (v, S, R, b0, s, m_s)
    _, S, R, b0, s, m_s = best
    res[vname] = loss_terms(score(te, S, R, b0), win[te].astype(float), s, base)
    pr(f"  {vname:9s} improvement {1000*res[vname].mean():.2f}+-{1000*1.96*res[vname].std()/np.sqrt(te.sum()):.2f} (m={m_s}, slope {s:.2f})")
for v in ("+lanes", "+all 35"):
    d = res[v] - res["strength"]
    pr(f"  gain {v}: {1000*d.mean():+.2f}+-{1000*1.96*d.std()/np.sqrt(len(d)):.2f}")
pr(f"  train games {tr.sum():,}, test games {te.sum():,}")
pr("done")
