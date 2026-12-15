"""Predicted-probability spread and tail calibration on held-out games, strength vs strength + pairs."""
import numpy as np
src = open(__file__.replace("spread.py", "followups.py")).read()
exec(src.split("# ---- (a)")[0] + "# ---- (c)" + src.split("# ---- (c)")[1].split("yV = win[VAL]")[0])
yV = win[VAL].astype(float); yT = win[TEST].astype(float)
for vname, groups in (("strength", None), ("+all 35 pair groups", GROUPS)):
    S, R, b0 = fit(TRAIN, 50, groups)
    s = fit_slope(score(VAL, S, R, b0), yV)
    p = sig(s * score(TEST, S, R, b0))
    fav = np.maximum(p, 1 - p)
    pr(f"{vname}: favourite >=0.55 {np.mean(fav>=.55):.2%}, >=0.60 {np.mean(fav>=.6):.2%}, >=0.65 {np.mean(fav>=.65):.2%}, >=0.70 {np.mean(fav>=.7):.3%}; SD of p {p.std():.4f}")
    for lo, hi in ((0, .35), (.35, .4), (.6, .65), (.65, 1)):
        m = (p >= lo) & (p < hi)
        pr(f"   [{lo:.2f},{hi:.2f}) n={m.sum():>8,} pred={p[m].mean():.3f} obs={yT[m].mean():.3f}")
pr("done")
