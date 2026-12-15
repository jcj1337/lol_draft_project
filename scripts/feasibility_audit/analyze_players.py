"""Player-history audit on the extracted memmaps, processed in hash partitions of players."""
import json
import sys

import numpy as np

D = sys.argv[1]
P = 16
meta = json.load(open(f"{D}/meta.json"))
L = lambda n: np.load(f"{D}/{n}.npy", mmap_mode="r")
champ = np.asarray(L("champ")); win = np.asarray(L("win")); t = np.asarray(L("t")); dur = np.asarray(L("dur"))
patch = np.asarray(L("patch")); pid = L("pid"); cf = np.asarray(L("cf"))
crawled = np.load(f"{D}/crawled_pid.npy")
roster_pid = np.load(f"{D}/roster_pid.npy"); roster_tier = np.load(f"{D}/roster_tier.npy")
K = len(meta["champ_names"])
NAMES = [meta["champ_names"][str(k)][1] or f"id{meta['champ_names'][str(k)][0]}" for k in range(K)]
N = len(win)
ROLES = ["top", "jg", "mid", "adc", "sup"]
pr = lambda *a: print(*a, flush=True)
pid_cols = [np.asarray(pid[:, s]) for s in range(10)]
el = dur >= 900

def appearances(k):
    """All appearances of players in hash partition k: pid, champ, role, time, won, game."""
    parts = []
    for s in range(10):
        g = np.where(pid_cols[s] % P == k)[0]
        y = win[g] if s < 5 else 1 - win[g]
        parts.append((pid_cols[s][g], champ[g, s], np.full(len(g), s % 5, np.int8), t[g], y, g.astype(np.int32)))
    return [np.concatenate(x) for x in zip(*parts)]

player_counts, player_crawled, pc_counts, pc_champ = [], [], [], []
PRIOR_EDGES = [0, 1, 3, 5, 10, 20, 50, 100, 200, 10**9]
prior_hist = np.zeros((2, len(PRIOR_EDGES) - 1, 2))   # crawled?, bucket, (n, wins)
total_prior_hist = np.zeros((len(PRIOR_EDGES) - 1, 2))
ot_n = np.zeros(K); ot_w = np.zeros(K); all_n = np.zeros(K); all_w = np.zeros(K)
pickups = np.zeros(K, np.int64)
pool_sizes = []
n_patches_played = []
app_total_ge = {20: 0, 50: 0, 100: 0}
app_total = 0
span_days = []
for k in range(P):
    p_, c_, r_, t_, y_, g_ = appearances(k)
    keep = el[g_]
    p_, c_, r_, t_, y_, g_ = p_[keep], c_[keep], r_[keep], t_[keep], y_[keep], g_[keep]
    up, inv, cnt = np.unique(p_, return_inverse=True, return_counts=True)
    isc = np.isin(up, crawled)
    player_counts.append(cnt); player_crawled.append(isc)
    key = inv.astype(np.int64) * 256 + c_
    ukey, kinv, kcnt = np.unique(key, return_inverse=True, return_counts=True)
    pc_counts.append(kcnt); pc_champ.append((ukey % 256).astype(np.int16))
    app_total += len(p_)
    for thr in app_total_ge:
        app_total_ge[thr] += int((kcnt[kinv] >= thr).sum())
    # prior games on this champion and in total, by time order
    o = np.lexsort((t_, key))
    ks = key[o]
    start = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1]
    grp = np.repeat(start, np.diff(np.r_[start, len(ks)]))
    prior = np.empty(len(ks), np.int64); prior[o] = np.arange(len(ks)) - grp
    o2 = np.lexsort((t_, inv))
    is2 = inv[o2]
    st2 = np.r_[0, np.flatnonzero(is2[1:] != is2[:-1]) + 1]
    grp2 = np.repeat(st2, np.diff(np.r_[st2, len(is2)]))
    tprior = np.empty(len(is2), np.int64); tprior[o2] = np.arange(len(is2)) - grp2
    b = np.digitize(prior, PRIOR_EDGES) - 1
    cr = isc[inv].astype(int)
    np.add.at(prior_hist, (cr, b, 0), 1); np.add.at(prior_hist, (cr, b, 1), y_)
    tb = np.digitize(tprior, PRIOR_EDGES) - 1
    m = isc[inv]
    total_prior_hist[:, 0] += np.bincount(tb[m], minlength=len(PRIOR_EDGES) - 1)
    total_prior_hist[:, 1] += np.bincount(tb[m], weights=y_[m], minlength=len(PRIOR_EDGES) - 1)
    # one-tricks: crawled-or-not players with >=30 in-window games and >=60% on this champion
    share = kcnt[kinv] / cnt[inv]
    ot = (cnt[inv] >= 30) & (share >= 0.6)
    all_n += np.bincount(c_, minlength=K); all_w += np.bincount(c_, weights=y_, minlength=K)
    ot_n += np.bincount(c_[ot], minlength=K); ot_w += np.bincount(c_[ot], weights=y_[ot], minlength=K)
    # pickups: crawled player, champion first seen >=14 days after the player's first game, with >=20 earlier games and >=20 games on it
    first_p = np.full(len(up), 2**31 - 1, np.int64); np.minimum.at(first_p, inv, t_)
    first_k = np.full(len(ukey), 2**31 - 1, np.int64); np.minimum.at(first_k, kinv, t_)
    kp = (ukey // 256).astype(np.int64)
    prior_at_first = np.zeros(len(ukey), np.int64)
    firstrow = (prior == 0)
    prior_at_first[kinv[firstrow]] = tprior[firstrow]
    pick = isc[kp] & (first_k - first_p[kp] >= 14 * 86400) & (prior_at_first >= 20) & (kcnt >= 20)
    pickups += np.bincount((ukey[pick] % 256).astype(np.int64), minlength=K)
    # champion pools of active crawled players
    act = isc & (cnt >= 100)
    pool10 = np.bincount(kp[kcnt >= 10], minlength=len(up))
    pool20 = np.bincount(kp[kcnt >= 20], minlength=len(up))
    pool_sizes.append(np.stack([pool10[act], pool20[act]], 1))
    last_p = np.zeros(len(up), np.int64); np.maximum.at(last_p, inv, t_)
    span_days.append(((last_p - first_p) / 86400)[isc])
    pp = np.unique(inv.astype(np.int64) * 16 + patch[g_])
    n_patches_played.append(np.bincount(pp // 16, minlength=len(up))[isc])
    pr(f"partition {k} done: {len(p_):,} appearances, {len(up):,} players")

cnt = np.concatenate(player_counts); isc = np.concatenate(player_crawled)
pr("\n== players (export-eligible games)")
pr(f"unique player hashes {len(cnt):,} (32-bit hash; expected collisions ~{len(cnt)**2/2/2**32:,.0f})")
pr(f"crawled players in data {isc.sum():,} of {len(crawled):,} crawled; incidental {(~isc).sum():,}")
for name, m in (("all", np.ones_like(isc)), ("crawled", isc), ("incidental", ~isc)):
    c = cnt[m]
    pr(f"  {name:10s} games/player quantiles(25,50,75,90,99) {np.quantile(c, [.25, .5, .75, .9, .99]).astype(int).tolist()} "
       f">=20: {(c>=20).sum():,} >=50: {(c>=50).sum():,} >=100: {(c>=100).sum():,} >=200: {(c>=200).sum():,} share of appearances {c.sum()/cnt.sum():.1%}")
sd = np.concatenate(span_days); npp = np.concatenate(n_patches_played)
pr(f"crawled players: active span days quantiles(25,50,75,90) {np.round(np.quantile(sd, [.25,.5,.75,.9]),1).tolist()}; "
   f"patches played hist {np.bincount(npp).tolist()}")
kc = np.concatenate(pc_counts); kch = np.concatenate(pc_champ)
pr(f"(player, champion) pairs {len(kc):,}: >=10 {(kc>=10).sum():,} >=20 {(kc>=20).sum():,} >=50 {(kc>=50).sum():,} "
   f">=100 {(kc>=100).sum():,} >=200 {(kc>=200).sum():,} max {kc.max()}")
pr("appearance share whose (player,champ) has >= N in-window games: " + ", ".join(f"{k}: {v/app_total:.1%}" for k, v in app_total_ge.items()))
per_champ50 = np.bincount(kch[kc >= 50], minlength=K)
per_champ100 = np.bincount(kch[kc >= 100], minlength=K)
picked = all_n > 0
pr("players per champion with >=50 in-window games on it, quantiles(10,25,50,75,90) across champions:",
   np.quantile(per_champ50[picked], [.1, .25, .5, .75, .9]).astype(int).tolist(),
   "| >=100:", np.quantile(per_champ100[picked], [.1, .25, .5, .75, .9]).astype(int).tolist())
lo = np.argsort(per_champ50 + (~picked) * 10**9)[:8]
pr("  fewest:", [(NAMES[i], int(per_champ50[i])) for i in lo])
pr("\nwin rate by prior in-window games on the same champion (raw, confounded):")
for ci, label in ((1, "crawled"), (0, "incidental")):
    row = prior_hist[ci]
    pr(f"  {label:10s} " + " ".join(f"[{PRIOR_EDGES[i]},{PRIOR_EDGES[i+1]}):{row[i,1]/max(row[i,0],1):.4f}(n={row[i,0]/1e6:.2f}M)" for i in range(len(row)) if row[i, 0]))
pr("crawled: win rate by prior in-window games in total:")
pr("  " + " ".join(f"[{PRIOR_EDGES[i]},{PRIOR_EDGES[i+1]}):{total_prior_hist[i,1]/max(total_prior_hist[i,0],1):.4f}(n={total_prior_hist[i,0]/1e6:.2f}M)" for i in range(len(total_prior_hist)) if total_prior_hist[i, 0]))
pr("\none-tricks (>=30 in-window games, >=60% on the champion):")
pr(f"  share of all appearances {ot_n.sum()/all_n.sum():.2%}; one-trick WR {ot_w.sum()/ot_n.sum():.4f} vs others {(all_w.sum()-ot_w.sum())/(all_n.sum()-ot_n.sum()):.4f}")
share = ot_n / np.maximum(all_n, 1)
infl = all_w / np.maximum(all_n, 1) - (all_w - ot_w) / np.maximum(all_n - ot_n, 1)
big = (all_n >= 20000)
top = np.argsort(-(share * big))[:12]
pr("  highest one-trick share (champ, share, WR inflation pp):", [(NAMES[i], round(share[i], 3), round(100 * infl[i], 2)) for i in top])
pr(f"  across champions with >=20k games: mean |inflation| {100*np.mean(np.abs(infl[big])):.2f}pp, max {100*np.max(np.abs(infl[big])):.2f}pp, "
   f"corr(share, inflation) {np.corrcoef(share[big], infl[big])[0,1]:.2f}")
pr("\nchampion pickups by crawled players (>=14 days after first game, >=20 prior games, >=20 games on it):")
pr(f"  total {pickups.sum():,}; per champion quantiles(10,25,50,75,90) {np.quantile(pickups[picked], [.1,.25,.5,.75,.9]).astype(int).tolist()}")
ps = np.concatenate(pool_sizes)
pr(f"\ncrawled players with >=100 games: {len(ps):,}; champions with >=10 games: quantiles(25,50,75) {np.quantile(ps[:,0],[.25,.5,.75]).tolist()}; "
   f"players with >=2 champions at >=20 games: {(ps[:,1]>=2).sum():,}")
pr("roster tiers", meta["tiers"], np.bincount(roster_tier).tolist())

# duo detection: same-team player pairs seen together repeatedly, against an opposite-team baseline
pr("\n== repeated co-occurrence (duo proxy), export-eligible games")
SAME = [(a, b) for a in range(5) for b in range(a + 1, 5)]
Q = 16
rep_same_games = np.zeros(N, bool)
role_pair_rep = {}
same_counts = {3: 0, 5: 0, 10: 0}; opp_counts = {3: 0, 5: 0, 10: 0}
same_total = 0; opp_total = 0
team_rep = np.zeros((N, 2), bool)
for q in range(Q):
    keys, gidx, tag = [], [], []
    for side in (0, 1):
        for (a, b) in SAME:
            x, y = pid_cols[5 * side + a], pid_cols[5 * side + b]
            lo_, hi_ = np.minimum(x, y), np.maximum(x, y)
            g = np.flatnonzero((lo_ % Q == q) & el)
            keys.append(lo_[g].astype(np.uint64) << 32 | hi_[g]); gidx.append(g); tag.append(np.full(len(g), side * 10 + SAME.index((a, b)), np.int8))
    keys = np.concatenate(keys); gidx = np.concatenate(gidx); tag = np.concatenate(tag)
    u, inv, c = np.unique(keys, return_inverse=True, return_counts=True)
    same_total += len(u)
    for th in same_counts:
        same_counts[th] += int((c >= th).sum())
    rep = c[inv] >= 5
    team_rep[gidx[rep], (tag[rep] >= 10).astype(int)] = True
    for j, (a, b) in enumerate(SAME):
        m = (tag % 10) == j
        role_pair_rep.setdefault((a, b), [0, 0])
        role_pair_rep[(a, b)][0] += int(rep[m].sum()); role_pair_rep[(a, b)][1] += int(m.sum())
    okeys = []
    for a in range(5):
        for b in range(5):
            x, y = pid_cols[a], pid_cols[5 + b]
            lo_, hi_ = np.minimum(x, y), np.maximum(x, y)
            g = np.flatnonzero((lo_ % Q == q) & el)
            okeys.append(lo_[g].astype(np.uint64) << 32 | hi_[g])
    ou, oc = np.unique(np.concatenate(okeys), return_counts=True)
    opp_total += len(ou)
    for th in opp_counts:
        opp_counts[th] += int((oc >= th).sum())
pr(f"same-team distinct player pairs {same_total:,}; seen >=3: {same_counts[3]:,} >=5: {same_counts[5]:,} >=10: {same_counts[10]:,}")
pr(f"opposite-team distinct pairs   {opp_total:,}; seen >=3: {opp_counts[3]:,} >=5: {opp_counts[5]:,} >=10: {opp_counts[10]:,}")
pr("same-team pair-slots that belong to a pair seen together >=5 times, by role pair:")
pr("  " + " ".join(f"{ROLES[a]}-{ROLES[b]}:{v[0]/v[1]:.2%}" for (a, b), v in role_pair_rep.items()))
anyrep = team_rep[el]
pr(f"games with a repeated same-team pair on a team: {anyrep.any(1).mean():.2%}; blue-only {np.mean(anyrep[:,0] & ~anyrep[:,1]):.2%}, red-only {np.mean(anyrep[:,1] & ~anyrep[:,0]):.2%}")
y = win[el]
bo = anyrep[:, 0] & ~anyrep[:, 1]; ro = anyrep[:, 1] & ~anyrep[:, 0]
pr(f"  blue win when only blue has a repeated pair {y[bo].mean():.4f} (n={bo.sum():,}); when only red has one {y[ro].mean():.4f} (n={ro.sum():,}); neither {y[~anyrep.any(1)].mean():.4f}")
pr("done")
