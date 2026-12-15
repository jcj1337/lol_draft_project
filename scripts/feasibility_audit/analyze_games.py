"""Game-level audit on the extracted memmaps: coverage, quality, champion and pair sample
sizes, moment estimates of matchup/synergy signal, rank buckets, meta drift."""
import json
import sys
from datetime import datetime, timezone

import numpy as np

D = sys.argv[1]
meta = json.load(open(f"{D}/meta.json"))
L = lambda n: np.asarray(np.load(f"{D}/{n}.npy", mmap_mode="r"))
champ, win, patch, plat, t, dur, ndp, nem, cf, tcol = (
    L(n) for n in ("champ", "win", "patch", "plat", "t", "dur", "ndp", "nem", "cf", "collected_at"))
K = len(meta["champ_names"])
NAMES = [meta["champ_names"][str(k)][1] or f"id{meta['champ_names'][str(k)][0]}" for k in range(K)]
PATCHES = {v: k for k, v in meta["patches"].items()}
PLATS = {v: k for k, v in meta["plats"].items()}
REGION_OF = {"NA1": "AMERICAS", "BR1": "AMERICAS", "LA1": "AMERICAS", "LA2": "AMERICAS", "EUW1": "EUROPE",
             "EUN1": "EUROPE", "TR1": "EUROPE", "ME1": "EUROPE", "RU": "EUROPE", "KR": "ASIA", "JP1": "ASIA", "OC1": "SEA", "SG2": "SEA",
             "TW2": "SEA", "VN2": "SEA"}
REGS = ["AMERICAS", "EUROPE", "ASIA", "SEA"]
reg = np.array([REGS.index(REGION_OF[PLATS[i]]) for i in range(len(PLATS))], dtype=np.int8)[plat]
ROLES = ["top", "jg", "mid", "adc", "sup"]
porder = sorted(PATCHES, key=lambda i: tuple(map(int, PATCHES[i].split("."))))
day = lambda s: datetime.fromtimestamp(int(s), timezone.utc).strftime("%Y-%m-%d")
logit = lambda p: np.log(p / (1 - p))
sig = lambda x: 1 / (1 + np.exp(-x))
N = len(win)
out = {}

def pr(*a):
    print(*a, flush=True)


def tab(mask):
    """(count, wins) per (patch, role, champ) over games in mask, both sides."""
    P = len(PATCHES)
    c = np.zeros(P * 5 * K); w_ = np.zeros(P * 5 * K)
    pm = patch[mask].astype(np.int64); y = win[mask]
    for s in range(10):
        idx = (pm * 5 + s % 5) * K + champ[mask, s]
        c += np.bincount(idx, minlength=P * 5 * K)
        w_ += np.bincount(idx, weights=(y if s < 5 else 1 - y), minlength=P * 5 * K)
    return c.reshape(P, 5, K), w_.reshape(P, 5, K)

# ---------------- A. coverage and quality
pr("== A. coverage")
pr("rows", N, "quality flags", meta["bad"])
el = dur >= 900
pr(f"export-eligible (>=15 min) {el.sum():,} ({el.mean():.3%}); <15min {(~el).sum():,}")
pr("duration quantiles (min)", np.round(np.quantile(dur, [.01, .05, .25, .5, .75, .95, .99]) / 60, 1).tolist())
for p in porder:
    m = patch == p
    pr(f"patch {PATCHES[p]}: {m.sum():>9,}  eligible {(m & el).sum():>9,}  {day(t[m].min())}..{day(t[m].max())}"
       f"  blue_win {win[m & el].mean():.4f}  emerald-crawled {cf[m].mean():.2%}")
pr("blue win (eligible)", round(win[el].mean(), 4), "+-", round(1.96 * 0.5 / np.sqrt(el.sum()), 4))
for i in sorted(PLATS, key=lambda i: -(plat == i).sum()):
    m = plat == i
    pr(f"  {PLATS[i]:5s} {m.sum():>9,} {m.mean():6.2%} blue_win {win[m & el].mean():.4f}")
for r, name in enumerate(REGS):
    m = reg == r
    pr(f"  region {name:9s} {m.sum():>9,} {m.mean():6.2%}")
pr("crawled_from emerald", int(cf.sum()), "diamond_plus", int((cf == 0).sum()))
pr("n_diamond_plus histogram", np.bincount(ndp, minlength=11).tolist())
pr("n_diamond_plus hist (diamond-crawled)", np.bincount(ndp[cf == 0], minlength=11).tolist())
pr("n_diamond_plus hist (emerald-crawled)", np.bincount(ndp[cf == 1], minlength=11).tolist())
pr("n_emerald hist (emerald-crawled)", np.bincount(nem[cf == 1], minlength=11).tolist())
lag = (tcol - t) / 3600
pr("collection lag hours quantiles", np.round(np.quantile(lag, [.05, .25, .5, .75, .95]), 1).tolist())
vcount = {}
for v, c in meta["versions"].items():
    vcount.setdefault(".".join(v.split(".")[:2]), []).append(c)
pr("game_version builds per patch", {k: len(v) for k, v in vcount.items()})
d0 = t.min() // 86400
dd = (t // 86400 - d0).astype(np.int32)
ndays = dd.max() + 1
daily = np.zeros((4, ndays), np.int64)
daily = np.bincount(reg.astype(np.int64) * ndays + dd, minlength=4 * ndays).reshape(4, ndays)
pr("days spanned", ndays, "first", day(t.min()), "last", day(t.max()))
pr("daily games per region (min/median/max over days with any data):")
for r, name in enumerate(REGS):
    x = daily[r][daily.sum(0) > 0]
    pr(f"  {name:9s} min {x.min():,} median {int(np.median(x)):,} max {x.max():,} zero-days {(x == 0).sum()}")
wk = np.add.reduceat(daily, np.arange(0, ndays, 7), axis=1)
pr("weekly games by region (rows AMERICAS,EUROPE,ASIA,SEA):")
for r in range(4):
    pr("  ", REGS[r][:4], " ".join(f"{x/1e3:6.0f}k" for x in wk[r]))
pr("  week starts", [day((d0 + w) * 86400) for w in range(0, ndays, 7)])

# ---------------- B. champions per role
pr("\n== B. champions")
E = el
cnt, wins = tab(E)
games_p = np.array([(E & (patch == p)).sum() for p in range(len(PATCHES))])
pr("distinct champions picked", int((cnt.sum((0, 1)) > 0).sum()), "champ index size", K)
for p in porder:
    share = cnt[p] / games_p[p]
    for thr in (0.01,):
        ok = share >= thr
        ns = cnt[p][ok]
        pr(f"patch {PATCHES[p]}: role-champ cells with >=1% pick: {ok.sum()} per-role {ok.sum(1).tolist()}"
           f" | games/cell quantiles(5,25,50,75) {np.quantile(ns, [.05, .25, .5, .75]).astype(int).tolist()}"
           f" | cells n>=1000: {(cnt[p] >= 1000).sum()} n>=200: {(cnt[p] >= 200).sum()} n>=1: {(cnt[p] > 0).sum()}")
tot = cnt.sum(0)
champ_tot = tot.sum(0)
role_share = tot / np.maximum(champ_tot, 1)
offrole = (role_share < 0.10) & (tot > 0)
pr(f"picks in a role holding <10% of that champion's picks: {tot[offrole].sum()/tot.sum():.2%}")
pr(f"picks in a role holding <5%: {tot[(role_share < 0.05) & (tot > 0)].sum()/tot.sum():.2%}")
flex = ((role_share >= 0.15).sum(0) >= 2) & (champ_tot > 0)
pr(f"flex champions (>=15% of picks in 2+ roles): {flex.sum()}: {[NAMES[k] for k in np.where(flex)[0]]}")
for p in porder:
    zero = [NAMES[k] for k in range(K) if cnt[p, :, k].sum() == 0 and champ_tot[k] > 0]
    if zero:
        pr(f"  champions absent in {PATCHES[p]}: {zero}")

# true variance of champion strength per role (method of moments), per patch, cells n>=200
def tau2(n, w, prior=None):
    ok = n >= 200
    p = w[ok] / n[ok]
    p0 = 0.5 if prior is None else prior[ok]
    d = p - p0
    return float(np.mean(d ** 2 - p * (1 - p) / n[ok])), int(ok.sum())

pr("champion-strength SD (pp, excess over binomial noise, cells n>=200):")
for r in range(5):
    vals = [tau2(cnt[p, r], wins[p, r]) for p in porder]
    pr(f"  {ROLES[r]:4s} " + " ".join(f"{PATCHES[p]}:{100*np.sqrt(max(v,0)):.2f}({k})" for p, (v, k) in zip(porder, vals)))

# bans
bans = L("bans")
nb = (bans != 255).sum(1)
pr(f"\nban slots used: mean {nb.mean():.2f}/10, games with all 10 bans {np.mean(nb == 10):.2%}")
bc = np.zeros(K, np.int64)
for j in range(10):
    m = bans[:, j] != 255
    bc += np.bincount(bans[m, j], minlength=K)
br = bc / N
top = np.argsort(-br)[:12]
pr("ban rate per game (either team, counts duplicates):", [(NAMES[k], round(br[k], 3)) for k in top])
pr(f"champions with ban rate >20%: {(br > .2).sum()}, >10%: {(br > .1).sum()}; top-10 share of bans {bc[top[:10]].sum()/bc.sum():.2%}")
dup_ban = 0
for i in range(0, N, 2_000_000):
    b = bans[i:i + 2_000_000].astype(np.int16)
    b[b == 255] = -1
    s = np.sort(b, 1)
    dup_ban += int(((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).any(1).sum())
pr(f"games where both teams banned the same champion: {dup_ban:,} ({dup_ban/N:.2%})")
del bans

# ---------------- C. pair sample sizes and moment estimates of interaction signal
pr("\n== C. pairs")
s_lr = {}
for p in porder:
    n_, w_ = cnt[p], wins[p]
    s_lr[p] = logit((w_ + 100) / (n_ + 200))  # shrunk role-champ marginal logits

LANE = [(r, r) for r in range(5)]
CROSS = [(a, b) for a in range(5) for b in range(5) if a < b]
ALLY = CROSS

def pair_tables(mask, a, b, enemy):
    """n, w over (i in role a, j in role b); w counts wins of i's team."""
    n = np.zeros(K * K, np.int64)
    w = np.zeros(K * K, np.int64)
    sides = [(a, 5 + b, win), (5 + a, b, 1 - win)] if enemy else [(a, b, win), (5 + a, 5 + b, 1 - win)]
    for sa, sb, ww in sides:
        idx = champ[mask, sa].astype(np.int64) * K + champ[mask, sb]
        n += np.bincount(idx, minlength=K * K)
        w += np.bincount(idx, weights=ww[mask], minlength=K * K).astype(np.int64)
    return n.reshape(K, K), w.reshape(K, K)

results = {}
for group, pairs, enemy in (("lane matchup", LANE, True), ("cross-role enemy", CROSS, True), ("ally synergy", ALLY, False)):
    for (a, b) in pairs:
        key = f"{group} {ROLES[a]}-{ROLES[b]}"
        rows = []
        cov_pooled = None
        npool = np.zeros((K, K), np.int64)
        for p in porder[:4]:
            m = E & (patch == p)
            n, w = pair_tables(m, a, b, enemy)
            npool += n
            sa, sb = s_lr[p][a], s_lr[p][b]
            expv = sig(sa[:, None] - sb[None, :]) if enemy else sig(sa[:, None] + sb[None, :])
            if a == b:
                tri = np.triu(np.ones((K, K), bool), 1)
            else:
                tri = np.ones((K, K), bool)
            ok = tri & (n >= 100)
            pp = w[ok] / n[ok]
            ex = pp - expv[ok]
            t2 = float(np.mean(ex ** 2 - pp * (1 - pp) / n[ok]))
            occ = n[tri].sum()
            rows.append((PATCHES[p], t2, int(ok.sum()), int((tri & (n > 0)).sum()),
                         n[tri & (n >= 1000)].sum() / occ, n[tri & (n >= 100)].sum() / occ, n, tri, ex, n[ok]))
        t2s = np.array([r[1] for r in rows])
        tau = np.sqrt(max(t2s.mean(), 0))
        n50 = 0.25 / max(t2s.mean(), 1e-9)
        cov50 = np.mean([r[6][r[7] & (r[6] >= n50)].sum() / r[6][r[7]].sum() for r in rows])
        results[key] = dict(tau_pp=100 * tau, n_for_reliability_half=n50, cov_n50=cov50,
                            cells_n100=np.mean([r[2] for r in rows]), cells_any=np.mean([r[3] for r in rows]),
                            occ_share_n1000=np.mean([r[4] for r in rows]), occ_share_n100=np.mean([r[5] for r in rows]),
                            tau_by_patch=[round(100 * np.sqrt(max(r[1], 0)), 2) for r in rows])
        pr(f"{key:28s} tau={100*tau:4.2f}pp n50={n50:8.0f} per-patch: cells(n>0)={results[key]['cells_any']:.0f} "
           f"cells(n>=100)={results[key]['cells_n100']:.0f} occ@n>=100={results[key]['occ_share_n100']:.1%} "
           f"occ@n>=1000={results[key]['occ_share_n1000']:.1%} occ@n>=n50={cov50:.1%} by-patch={results[key]['tau_by_patch']}")
out["pairs"] = results

# ---------------- D. additive strength model as a counting baseline: spread, calibration, rank buckets
pr("\n== D. additive marginal model (counting only, half A estimates, half B evaluates)")
rng = np.random.default_rng(0)
half = rng.random(N) < 0.5

def marg(mask, prior_m=200):
    c, w_ = tab(mask)
    return logit((w_ + prior_m / 2) / (c + prior_m)), win[mask].mean()

def score(mask, S, bw):
    z = np.full(mask.sum(), logit(bw))
    for s in range(10):
        z += (1 if s < 5 else -1) * S[patch[mask], s % 5, champ[mask, s]]
    return z

def evalz(z, y, slope=None):
    if slope is None:
        slope = 1.0
        for _ in range(25):
            p = sig(slope * z); g = np.sum((p - y) * z); h = np.sum(p * (1 - p) * z * z); slope -= g / h
    p = sig(slope * z)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    base = y.mean(); ll0 = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    auc_est = None
    return slope, ll0 - ll, p

S, bw = marg(E & half)
mB = E & ~half
zB = score(mB, S, bw)
yB = win[mB].astype(float)
slope, imp, pB = evalz(zB, yB)
pr(f"half-B games {mB.sum():,}: fitted slope {slope:.3f}, logloss improvement vs constant {imp*1000:.2f} x1e-3")
fav = np.maximum(pB, 1 - pB)
for thr in (0.55, 0.60, 0.65):
    pr(f"  share of games with favourite >= {thr:.2f}: {np.mean(fav >= thr):.3%}")
bins = [0, .35, .4, .45, .5, .55, .6, .65, 1]
pr("  calibration (pred bin: n, mean pred, observed blue win):")
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (pB >= lo) & (pB < hi)
    if m.sum():
        pr(f"   [{lo:.2f},{hi:.2f}) n={m.sum():>9,} pred={pB[m].mean():.3f} obs={yB[m].mean():.3f}")
srt = np.argsort(zB)
y_s = yB[srt]
pos = np.arange(1, len(y_s) + 1)
auc = (pos[y_s == 1].sum() - y_s.sum() * (y_s.sum() + 1) / 2) / (y_s.sum() * (len(y_s) - y_s.sum()))
pr(f"  AUC {auc:.4f}")

pr("\nrank buckets by n_diamond_plus (equal-size subsamples, within-bucket half A/B):")
buckets = {"ndp 0-2": ndp <= 2, "ndp 3-5": (ndp >= 3) & (ndp <= 5), "ndp 6-7": (ndp >= 6) & (ndp <= 7), "ndp 8-10": ndp >= 8}
sizes = {k: (E & v).sum() for k, v in buckets.items()}
nsub = min(sizes.values())
pr("  bucket sizes", {k: int(v) for k, v in sizes.items()}, "subsample", int(nsub))
for k, v in buckets.items():
    idx = np.where(E & v)[0]
    pick = np.zeros(N, bool)
    pick[rng.choice(idx, nsub, replace=False)] = True
    S_k, bw_k = marg(pick & half)
    mb = pick & ~half
    sl, im, _ = evalz(score(mb, S_k, bw_k), win[mb].astype(float))
    c, w_ = tab(pick)
    t2 = np.mean([tau2(c[p, r], w_[p, r])[0] for p in porder[:4] for r in range(5)])
    pr(f"  {k:9s} blue_win {win[pick].mean():.4f} slope {sl:.3f} improvement {im*1000:.2f}e-3 champ-strength SD {100*np.sqrt(max(t2,0)):.2f}pp")

# disattenuated correlation of champion strength between Emerald-crawled and Diamond+ lobbies
pr("\nchampion WR agreement across rank groups (role-champ cells, patches pooled per patch, n>=500 in both):")
wr_table = tab
gA = E & (ndp >= 8); gB = E & (ndp <= 2)
def split_corr(mask):
    h1, h2 = wr_table(mask & half), wr_table(mask & ~half)
    return h1, h2
a1, a2 = split_corr(gA); b1, b2 = split_corr(gB)
ok = (a1[0] >= 250) & (a2[0] >= 250) & (b1[0] >= 250) & (b2[0] >= 250)
wa1, wa2, wb1, wb2 = (x[1][ok] / x[0][ok] for x in (a1, a2, b1, b2))
r = lambda x, y: np.corrcoef(x, y)[0, 1]
relA, relB = r(wa1, wa2), r(wb1, wb2)
cross = np.mean([r(wa1, wb1), r(wa1, wb2), r(wa2, wb1), r(wa2, wb2)])
pr(f"  cells {ok.sum()} split-half reliability ndp>=8 {relA:.3f}, ndp<=2 {relB:.3f}, raw cross r {cross:.3f}, "
   f"disattenuated {cross/np.sqrt(relA*relB):.3f}")

# ---------------- E. meta drift inside and across patches; regions
pr("\n== E. meta")
def half_tables(mask_first, mask_second):
    return wr_table(mask_first), wr_table(mask_second)
for i, p in enumerate(porder[:4]):
    m = E & (patch == p)
    med = np.median(t[m])
    (c1, w1), (c2, w2) = half_tables(m & (t < med), m & (t >= med))
    n1, n2 = (m & (t < med)).sum(), (m & (t >= med)).sum()
    ok = (c1[p] >= 500) & (c2[p] >= 500)
    wr1 = w1[p][ok] / c1[p][ok]; wr2 = w2[p][ok] / c2[p][ok]
    pr1 = c1[p][ok] / n1; pr2 = c2[p][ok] / n2
    dlog = np.log(pr2 / pr1)
    noise1 = np.mean(wr1 * (1 - wr1) / c1[p][ok])
    rel = r(wr1, wr2)
    pr(f"  {PATCHES[p]} cells {ok.sum()}: WR first-half vs second-half r={rel:.3f}; "
       f"corr(WR1, log pickrate change)={r(wr1, dlog):.3f}; SD log pickrate change {dlog.std():.3f}")
    if i + 1 < 4:
        q = porder[i + 1]
        m2 = E & (patch == q)
        med2 = np.median(t[m2])
        (c3, w3) = wr_table(m2 & (t < med2))
        ok2 = (c2[p] >= 500) & (c3[q] >= 500)
        pr(f"     {PATCHES[p]} 2nd half -> {PATCHES[q]} 1st half: WR r={r(w2[p][ok2]/c2[p][ok2], w3[q][ok2]/c3[q][ok2]):.3f} "
           f"pickrate log r={r(np.log(c2[p][ok2]), np.log(c3[q][ok2])):.3f}")

pr("\nregional agreement per patch (role-champ cells with >=300 games in every region):")
for p in porder[:4]:
    tabs = [wr_table(E & (patch == p) & (reg == g)) for g in range(4)]
    ng = [(E & (patch == p) & (reg == g)).sum() for g in range(4)]
    ok = np.all([tb[0][p] >= 300 for tb in tabs], axis=0)
    prs = [np.log(tb[0][p][ok] / n) for tb, n in zip(tabs, ng)]
    wrs = [tb[1][p][ok] / tb[0][p][ok] for tb in tabs]
    pr(f"  {PATCHES[p]} cells {ok.sum()} log-pickrate r: " + " ".join(
        f"{REGS[x][:2]}-{REGS[y][:2]}={r(prs[x], prs[y]):.2f}" for x in range(4) for y in range(x + 1, 4))
       + " | WR r: " + " ".join(f"{REGS[x][:2]}-{REGS[y][:2]}={r(wrs[x], wrs[y]):.2f}" for x in range(4) for y in range(x + 1, 4)))

daily_rc = None
pr("\nper-day sample for a role-champ at 3% pick rate in role: games/day by region (median day):")
for g in range(4):
    x = daily[g][daily[g] > 0]
    pr(f"  {REGS[g]:9s} {np.median(x)*0.03:.0f} games/day -> SE of daily WR {100*0.5/np.sqrt(np.median(x)*0.03):.1f}pp")

json.dump(out, open(f"{D}/results_games.json", "w"), indent=1, default=float)
pr("done")
