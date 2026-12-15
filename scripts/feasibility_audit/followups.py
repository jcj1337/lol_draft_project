"""Follow-ups: pick-weighted signal estimates, rank-bucket SEs, side by region, and a counting-only
learning curve (strength vs strength + empirically-Bayes-shrunk pair residuals)."""
import json
import sys

import numpy as np

D = sys.argv[1]
meta = json.load(open(f"{D}/meta.json"))
L = lambda n: np.asarray(np.load(f"{D}/{n}.npy", mmap_mode="r"))
champ, win, patch, dur, ndp, plat = (L(n) for n in ("champ", "win", "patch", "dur", "ndp", "plat"))
K = len(meta["champ_names"]); P = len(meta["patches"])
PATCHES = {v: k for k, v in meta["patches"].items()}
PLATS = {v: k for k, v in meta["plats"].items()}
porder = sorted(PATCHES, key=lambda i: tuple(map(int, PATCHES[i].split("."))))
ROLES = ["top", "jg", "mid", "adc", "sup"]
logit = lambda p: np.log(p / (1 - p)); sig = lambda x: 1 / (1 + np.exp(-x))
pr = lambda *a: print(*a, flush=True)
N = len(win)
E = dur >= 900
rng = np.random.default_rng(1)
u = rng.random(N)
TEST = E & (u < 0.25); VAL = E & (u >= 0.25) & (u < 0.32); TRAIN = E & (u >= 0.32)

def tab(mask):
    c = np.zeros(P * 5 * K); w_ = np.zeros(P * 5 * K)
    pm = patch[mask].astype(np.int64); y = win[mask]
    for s in range(10):
        idx = (pm * 5 + s % 5) * K + champ[mask, s]
        c += np.bincount(idx, minlength=P * 5 * K)
        w_ += np.bincount(idx, weights=(y if s < 5 else 1 - y), minlength=P * 5 * K)
    return c.reshape(P, 5, K), w_.reshape(P, 5, K)

GROUPS = [(r, r, True) for r in range(5)] + [(a, b, True) for a in range(5) for b in range(a + 1, 5)] \
    + [(a, b, False) for a in range(5) for b in range(a + 1, 5)]
gname = lambda g: f"{'lane' if g[0]==g[1] else ('enemy' if g[2] else 'ally')} {ROLES[g[0]]}-{ROLES[g[1]]}"

def pair_tab(mask, a, b, enemy):
    n = np.zeros(P * K * K); w = np.zeros(P * K * K)
    pm = patch[mask].astype(np.int64); y = win[mask]
    sides = [(a, 5 + b, y), (5 + a, b, 1 - y)] if enemy else [(a, b, y), (5 + a, 5 + b, 1 - y)]
    for sa, sb, ww in sides:
        idx = (pm * K + champ[mask, sa]) * K + champ[mask, sb]
        n += np.bincount(idx, minlength=P * K * K)
        w += np.bincount(idx, weights=ww, minlength=P * K * K)
    return n.reshape(P, K, K), w.reshape(P, K, K)

# ---- (a) pick-weighted signal, meta cells only (>=1% of role picks in the patch)
pr("== (a) pick-weighted signal SDs, cells with >=1% pick share, patches 16.19-16.22")
c_all, w_all = tab(E)
games = np.array([(E & (patch == p)).sum() for p in range(P)])
meta_cell = c_all / games[:, None, None] >= 0.01
for r in range(5):
    num = den = 0.0
    for p in porder[:4]:
        n = c_all[p, r]; ok = meta_cell[p, r]
        q = w_all[p, r][ok] / n[ok]
        num += np.sum(n[ok] * ((q - 0.5) ** 2 - q * (1 - q) / n[ok])); den += n[ok].sum()
    pr(f"  strength {ROLES[r]:4s} pick-weighted SD {100*np.sqrt(max(num/den,0)):.2f}pp")
S_full = logit((w_all + 100) / (c_all + 200))
tau_w = {}
for g in GROUPS:
    a, b, enemy = g
    n, w = pair_tab(E, a, b, enemy)
    num = den = num_u = k_u = 0.0
    for p in porder[:4]:
        expv = sig(S_full[p, a][:, None] - S_full[p, b][None, :]) if enemy else sig(S_full[p, a][:, None] + S_full[p, b][None, :])
        ok = (n[p] >= 100) & meta_cell[p, a][:, None] & meta_cell[p, b][None, :]
        if a == b:
            ok &= np.triu(np.ones((K, K), bool), 1)
        q = w[p][ok] / n[p][ok]; d2 = (q - expv[ok]) ** 2 - q * (1 - q) / n[p][ok]
        num += np.sum(n[p][ok] * d2); den += n[p][ok].sum(); num_u += d2.sum(); k_u += ok.sum()
    tau_w[g] = num / den
    pr(f"  {gname(g):16s} pick-weighted tau {100*np.sqrt(max(num/den,0)):.2f}pp  unweighted(meta cells) {100*np.sqrt(max(num_u/k_u,0)):.2f}pp  cells {int(k_u/4)}/patch")

# ---- (b) side advantage by region and rank
pr("\n== (b) blue-side win rate with 95% CI")
REG = {"NA1": "AM", "BR1": "AM", "LA1": "AM", "LA2": "AM", "EUW1": "EU", "EUN1": "EU", "TR1": "EU", "ME1": "EU", "RU": "EU",
       "KR": "AS", "JP1": "AS", "OC1": "SEA", "SG2": "SEA", "TW2": "SEA", "VN2": "SEA"}
for i in sorted(PLATS, key=lambda i: -(plat == i).sum())[:13]:
    m = E & (plat == i)
    pr(f"  {PLATS[i]:5s} {win[m].mean():.4f} +- {1.96*np.sqrt(.25/m.sum()):.4f}")
for lo, hi in ((0, 2), (3, 5), (6, 7), (8, 10)):
    m = E & (ndp >= lo) & (ndp <= hi)
    pr(f"  ndp {lo}-{hi}: {win[m].mean():.4f} +- {1.96*np.sqrt(.25/m.sum()):.4f}")

# ---- (c) counting-only learning curve
def fit(mask, m_s, with_pairs):
    c, w_ = tab(mask)
    S = logit((w_ + m_s / 2) / (c + m_s))
    R = {}
    if with_pairs:
        for g in with_pairs:
            a, b, enemy = g
            n, w = pair_tab(mask, a, b, enemy)
            expv = sig(S[:, a, :, None] - S[:, b, None, :]) if enemy else sig(S[:, a, :, None] + S[:, b, None, :])
            ok = n >= 50
            q = np.where(ok, w / np.maximum(n, 1), 0)
            d2 = ((q - expv) ** 2 - q * (1 - q) / np.maximum(n, 1))[ok]
            t2 = max(np.sum(n[ok] * d2) / n[ok].sum(), 1e-6)
            shrink = n / (n + 0.25 / t2)
            R[g] = shrink * (w - n * expv) / np.maximum(n, 1) / (expv * (1 - expv))
    return S, R, logit(win[mask].mean())

def score(mask, S, R, b0):
    pm = patch[mask]; ch = champ[mask]
    z = np.full(mask.sum(), b0)
    for s in range(10):
        z += (1 if s < 5 else -1) * S[pm, s % 5, ch[:, s]]
    for (a, b, enemy), Rg in R.items():
        if enemy and a == b:
            z += Rg[pm, ch[:, a], ch[:, 5 + a]]
        elif enemy:
            z += Rg[pm, ch[:, a], ch[:, 5 + b]] - Rg[pm, ch[:, 5 + a], ch[:, b]]
        else:
            z += Rg[pm, ch[:, a], ch[:, b]] - Rg[pm, ch[:, 5 + a], ch[:, 5 + b]]
    return z

def fit_slope(z, y):
    s = 1.0
    for _ in range(30):
        p = sig(s * z); s -= np.sum((p - y) * z) / np.sum(p * (1 - p) * z * z)
    return s

def loss_terms(z, y, s, base):
    p = sig(s * z); ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = -(y * np.log(base) + (1 - y) * np.log(1 - base))
    return ll0 - ll

yV = win[VAL].astype(float); yT = win[TEST].astype(float)
LANES = GROUPS[:5]
VARIANTS = {"strength": None, "+lanes": LANES, "+all 35 pair groups": GROUPS}
pr(f"\n== (c) counting-only learning curve; test {TEST.sum():,} games, val {VAL.sum():,}, train pool {TRAIN.sum():,}")
pr("   improvement over constant on test (x1e-3, +- 1.96 SE) and gain vs strength at the same size")
tr_idx = np.flatnonzero(TRAIN); rng.shuffle(tr_idx)
for size in (100_000, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, len(tr_idx)):
    m = np.zeros(N, bool); m[tr_idx[:size]] = True
    base = win[m].mean()
    res = {}
    for vname, groups in VARIANTS.items():
        best = None
        for m_s in (50, 200, 1000):
            S, R, b0 = fit(m, m_s, groups)
            zV = score(VAL, S, R, b0); s = fit_slope(zV, yV)
            v = loss_terms(zV, yV, s, base).mean()
            if best is None or v > best[0]:
                best = (v, m_s, s, S, R, b0)
        _, m_s, s, S, R, b0 = best
        res[vname] = (loss_terms(score(TEST, S, R, b0), yT, s, base), m_s, s)
    a = res["strength"][0]
    line = f"  n={size:>9,}"
    for vname, (lt, m_s, s) in res.items():
        line += f" | {vname}: {1000*lt.mean():5.2f}+-{1000*1.96*lt.std()/np.sqrt(len(lt)):.2f} (m={m_s},slope={s:.2f})"
        if vname != "strength":
            dlt = lt - a
            line += f" gain {1000*dlt.mean():+.2f}+-{1000*1.96*dlt.std()/np.sqrt(len(dlt)):.2f}"
    pr(line)

# ---- (d) rank buckets with SEs (3 seeds, equal subsample, strength counting model)
pr("\n== (d) rank buckets, equal-size subsamples, strength-only counting model, 3 seeds")
buckets = {"ndp 0-2": ndp <= 2, "ndp 3-5": (ndp >= 3) & (ndp <= 5), "ndp 6-7": (ndp >= 6) & (ndp <= 7), "ndp 8-10": ndp >= 8}
nsub = min((E & v).sum() for v in buckets.values())
for k, v in buckets.items():
    vals = []
    for seed in range(3):
        r_ = np.random.default_rng(100 + seed)
        idx = r_.choice(np.flatnonzero(E & v), nsub, replace=False)
        r_.shuffle(idx)
        tr = np.zeros(N, bool); tr[idx[: int(nsub * .7)]] = True
        va = np.zeros(N, bool); va[idx[int(nsub * .7): int(nsub * .8)]] = True
        te = np.zeros(N, bool); te[idx[int(nsub * .8):]] = True
        best = None
        for m_s in (200, 1000, 3000):
            S, R, b0 = fit(tr, m_s, None)
            zv = score(va, S, R, b0); s = fit_slope(zv, win[va].astype(float))
            vv = loss_terms(zv, win[va].astype(float), s, win[tr].mean()).mean()
            if best is None or vv > best[0]:
                best = (vv, S, R, b0, s)
        _, S, R, b0, s = best
        lt = loss_terms(score(te, S, R, b0), win[te].astype(float), s, win[tr].mean())
        vals.append((lt.mean(), lt.std() / np.sqrt(len(lt))))
    mu = np.mean([x[0] for x in vals]); se = np.mean([x[1] for x in vals])
    pr(f"  {k:9s} improvement {1000*mu:.2f}e-3 (seeds {[round(1000*x[0],2) for x in vals]}, per-seed 1.96SE {1000*1.96*se:.2f})")
pr("done")
