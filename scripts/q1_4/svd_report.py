"""Figures and the markdown report of M5.0 from outputs/q1_4/m5/svd.json. Reads no data.

    python -m scripts.q1_4.svd_report [--out outputs/q1_4] [--smoke]

Writes outputs/q1_4/m5/svd.md and outputs/q1_4/m5/figures/*.png. Gains and costs are in nats x 10^-3 with
player-clustered 95% intervals. A cost is the compressed model's mean validation log loss minus LR3's.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FAMILY = {"lane": "Lane matchups", "cross_role": "Cross-role enemy pairs", "ally": "Ally pairs"}
COLOR = {"lane": "#257de0", "cross_role": "#f47230", "ally": "#00b894"}
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ROLES = ("top", "jungle", "mid", "adc", "support")
EPS = 0.2


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlesize": 9.5, "axes.titlecolor": INK, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
                         "lines.linewidth": 2, "lines.markersize": 4})
    return plt


def ks(d: dict) -> list[int]:
    return sorted(int(k) for k in d)


def fam_groups(R, fam):
    return [g for g in R["structure"]["groups"] if g["block"] == fam]


def k_of(g: dict, r: int) -> float:
    return r / 2 if g["lane"] else r


def x1000(e: dict) -> tuple[float, float, float]:
    return e["value"] * 1e3, e["low"] * 1e3, e["high"] * 1e3


def fmt(e: dict, digits: int = 3) -> str:
    v, lo, hi = x1000(e)
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# ------------------------------------------------------------------------------------------- figures


def fig_spectra(plt, R, path, fam):
    groups = fam_groups(R, fam)
    nulls = {n["group"]: n for n in R["nulls"]["selected"]}
    cols = 5
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 2.9 * rows), sharex=True, sharey=True, squeeze=False)
    lo, hi = np.inf, 0.0
    for ax, g in zip(axes.flat, groups):
        s = np.array(g["singular_values"][:40])
        n = nulls[g["group"]]
        cut = np.array(n["cut"][:40])
        i = np.arange(1, len(s) + 1)
        ax.fill_between(i[:len(cut)], 1e-4, cut, color=GRID, lw=0, label="noise floor (95% of the analytic null's same-index value)")
        ax.axhline(n["null_top_q95"], color=NEUTRAL, lw=1, ls="--", label="max rule cut (95% of the null's largest value)")
        ax.plot(i, s, color=COLOR[fam], marker="o", ms=3, label="LR3 table")
        ax.set_yscale("log")
        ax.set_title(f"{g['name']}\nabove floor: Horn {n['horn']}, max rule {n['max_rule']}", loc="left", fontsize=8.5)
        lo, hi = min(lo, s[:40].min(), cut.min()), max(hi, s.max())
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    for ax in axes.flat:
        ax.set_ylim(lo * 0.8, hi * 1.3)
    for ax in axes[-1]:
        ax.set_xlabel("singular value index i")
    for ax in axes[:, 0]:
        ax.set_ylabel("singular value (log-odds)")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for ax in axes.flat:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", ncol=3, fontsize=8, bbox_to_anchor=(0.0, 0.0))
    fig.suptitle(f"{FAMILY[fam]}: singular values of LR3's tables against the analytic noise floor", x=0.01, y=1.0, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07 if rows == 1 else 0.03, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_shares(plt, R, path):
    W = {w["group"]: w for w in R["weighted"]["groups"]}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True, sharey=True)
    for c, fam in enumerate(FAMILY):
        for row, kind in enumerate(("unweighted", "weighted")):
            ax = axes[row, c]
            curves = []
            for g in fam_groups(R, fam):
                if kind == "unweighted":
                    sh = np.array(g["shares"])
                    x = np.array([k_of(g, r) for r in range(len(sh))])
                else:
                    rk = W[g["group"]]["ranks"]
                    x = np.array(ks(rk), float)
                    sh = np.array([rk[str(k)]["weighted_share"] for k in ks(rk)])
                m = x <= 32
                ax.plot(x[m], sh[m], color=NEUTRAL, lw=0.8, alpha=0.7)
                curves.append(np.interp([1, 2, 4, 8, 16, 32], x[m], sh[m]))
            med = np.median(curves, axis=0)
            ax.plot([1, 2, 4, 8, 16, 32], med, color=COLOR[fam], marker="o", label="median over groups")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 16, 32])
            ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
            ax.set_ylim(0, 1)
            ax.set_title(f"{FAMILY[fam]}, {kind}", loc="left")
            if c == 0:
                ax.set_ylabel("share of squared coefficients kept" if kind == "unweighted" else "share of game-weighted error removed")
            if row == 1:
                ax.set_xlabel("coordinates per champion, k (lane rank 2k)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("How much of each table a rank-k approximation keeps (gray: one group each). Not a share of outcome information.",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def fig_weighted_vs_unweighted(plt, R, path, k=8):
    W = {w["group"]: w for w in R["weighted"]["groups"]}
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for fam in FAMILY:
        xs, ys = [], []
        for g in fam_groups(R, fam):
            r = min(int(2 * k if g["lane"] else k), len(g["shares"]) - 1)
            xs.append(g["shares"][r])
            ys.append(W[g["group"]]["ranks"][str(k)]["weighted_share"])
        ax.scatter(xs, ys, s=40, color=COLOR[fam], edgecolor="white", linewidth=1.5, label=FAMILY[fam], zorder=3)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"unweighted: share of squared coefficients kept at k = {k}")
    ax.set_ylabel(f"weighted: share of game-weighted error removed at k = {k}")
    ax.legend(loc="lower right")
    ax.set_title("Weighted against unweighted reconstruction, one point per group", loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_predictive(plt, R, path):
    P = R["predictive"]["methods"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False)
    panels = [("lane", "Lane tables"), ("cross_role", "Cross-role tables"), ("ally", "Ally tables"), ("all", "All 25 tables")]
    for ax, (key, title) in zip(axes, panels):
        for method, color, style in (("weighted", "#257de0", "-"), ("unweighted", "#f47230", "--")):
            rk = P[method]
            x = ks(rk)
            e = [rk[str(k)]["all"] if key == "all" else rk[str(k)]["classes"][key] for k in x]
            v = np.array([x1000(i) for i in e])
            xp = np.array([max(k, 0.5) for k in x], float)
            ax.plot(xp, v[:, 0], color=color, ls=style, marker="o", label=method)
            ax.fill_between(xp, v[:, 1], v[:, 2], color=color, alpha=0.15, lw=0)
        ax.axhline(EPS, color=NEUTRAL, lw=1, ls=":")
        ax.axhline(0, color=NEUTRAL, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["0", "1", "2", "4", "8", "16", "32"])
        ax.set_title(title, loc="left")
        ax.set_xlabel("k (0 = main effects only)")
    axes[0].set_ylabel("validation cost, nats x 10^-3")
    axes[0].text(0.55, EPS, " ε", color=MUTED, va="bottom")
    axes[-1].legend(loc="upper right")
    fig.suptitle("Validation log-loss cost of replacing LR3's tables by rank-k approximations (95% intervals, player-clustered)",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def fig_predictive_groups(plt, R, path):
    P = R["predictive"]["methods"]["weighted"]
    groups = R["structure"]["groups"]
    fig, axes = plt.subplots(5, 5, figsize=(13, 11), sharex=True)
    for ax, g in zip(axes.flat, groups):
        x = ks(P)
        v = np.array([x1000(P[str(k)]["groups"][str(g["group"])]) for k in x])
        xp = np.array([max(k, 0.5) for k in x], float)
        ax.plot(xp, v[:, 0], color=COLOR[g["block"]], marker="o", ms=3)
        ax.fill_between(xp, v[:, 1], v[:, 2], color=COLOR[g["block"]], alpha=0.15, lw=0)
        ax.axhline(0, color=NEUTRAL, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.5, 2, 8, 32])
        ax.set_xticklabels(["0", "2", "8", "32"])
        ax.set_title(g["name"], loc="left", fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("k")
    for ax in axes[:, 0]:
        ax.set_ylabel("cost x 10^-3")
    fig.suptitle("Each group compressed alone (weighted), other tables unchanged: validation cost against k", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def fig_reproducibility(plt, R, path):
    rep = {g["group"]: g for g in R["replication"]["groups"]}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, fam in zip(axes, FAMILY):
        meds, floors = [], []
        top = 16 if fam == "lane" else 32
        grid = np.arange(1, top + 1)
        for g in fam_groups(R, fam):
            c = rep[g["group"]]["curve"]
            x = np.array([k_of(g, row["r"]) for row in c])
            y = np.array([row["mean_cos2"] for row in c])
            f = np.array([row["floor"] for row in c])
            ax.plot(x, y, color=NEUTRAL, lw=0.8, alpha=0.7)
            meds.append(np.interp(grid, x, y))
            floors.append(np.interp(grid, x, f))
        ax.plot(grid, np.median(meds, axis=0), color=COLOR[fam], lw=2.2, label="median over groups")
        ax.plot(grid, np.median(floors, axis=0), color=INK, lw=1, ls="--", label="random subspaces")
        ax.set_xticks([1, 4, 8, 16] + ([] if fam == "lane" else [24, 32]))
        ax.set_ylim(0, 1)
        ax.set_title(FAMILY[fam], loc="left")
        ax.set_xlabel("k (top-k subspace; lane rank 2k)")
    axes[0].set_ylabel("mean squared cosine between halves")
    axes[0].legend(loc="upper right")
    fig.suptitle("Split-half reproducibility of each table's leading subspaces (gray: one group, mean of 3 keys)", x=0.01, ha="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def short(name: str) -> str:
    return (name.replace(" vs enemy ", " v ").replace(" with ", " + ").replace(" lane", " lane")
            .replace("support", "sup").replace("jungle", "jg"))


def fig_alignment(plt, R, path, r=4):
    A = R["replication"]["alignment"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 12.5))
    im = None
    for ax, role in zip(axes.flat, ROLES):
        d = A[role]["by_rank"][str(r)]
        M = np.array(d["matrix"], float)
        np.fill_diagonal(M, d["ceiling"])
        im = ax.imshow(M, vmin=0, vmax=1, cmap=_blues())
        labels = [short(t.replace(" (row)", "").replace(" (col)", "")) for t in A[role]["tables"]]
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.grid(False)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.6 else INK, fontweight="bold" if i == j else "normal")
        ax.set_title(f"{role} champions: random floor {d['floor']:.2f}\n90% of the nine subspaces fit in "
                     f"{d['union_dimension_90']} of {d['union_if_independent']} dimensions", loc="left", fontsize=9)
    axes.flat[-1].axis("off")
    fig.colorbar(im, ax=axes.flat[-1], location="left", shrink=0.7, label="mean squared principal cosine")
    fig.suptitle(f"Do the tables touching a role share its champions' top-{r} subspace? Off-diagonal: between two tables. "
                 "Diagonal (bold): one table across split halves, the ceiling.", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3)
    fig.savefig(path)
    plt.close(fig)


def _blues():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blues", ["#ffffff", *BLUES])


def fig_tails(plt, R, path):
    T = {t["group"]: t for t in R["replication"]["tails"]}
    from scipy.stats import norm
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), sharey=True, sharex=True)
    for row, (which, label) in enumerate((("k8", "after k = 8"), ("noise_floor_rank", "after the Horn noise-floor rank"))):
        for ax, fam in zip(axes[row], FAMILY):
            for g in fam_groups(R, fam):
                z = np.array(T[g["group"]][which]["z_sample"])
                q = norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
                ax.plot(q, z, color=COLOR[fam], lw=0.9, alpha=0.55)
            ax.plot([-4, 4], [-4, 4], color=INK, lw=1, ls="--", label="Gaussian")
            ax.set_xlim(-4, 4)
            ax.set_ylim(-8, 8)
            ax.set_title(f"{FAMILY[fam]}, {label}", loc="left", fontsize=9.5)
        axes[row, 0].set_ylabel("residual quantile (robust z)")
    for ax in axes[-1]:
        ax.set_xlabel("Gaussian quantile")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("QQ plots of truncation residuals in cells with at least 1,000 games (one line per group), "
                 "divided by analytic noise and rescaled to unit robust spread", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def fig_noise_calibration(plt, R, path):
    E = [e for e in R["replication"]["empirical_noise"] if "ratio_to_analytic_null" in e]
    fam_of = {g["group"]: g["block"] for g in R["structure"]["groups"]}
    lane_of = {g["group"]: g["lane"] for g in R["structure"]["groups"]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for fam in FAMILY:
        for e in E:
            if fam_of[e["group"]] == fam:
                y = np.array(e["ratio_to_analytic_null"][:40])
                ax.plot(np.arange(1, len(y) + 1), y, color=COLOR[fam], lw=0.9, alpha=0.7)
        ax.plot([], [], color=COLOR[fam], label=FAMILY[fam])
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.set_ylim(0, 2)
    ax.set_xlabel("singular value index i")
    ax.set_ylabel("empirical / analytic noise singular value")
    ax.set_title("Split-half noise against the analytic null (both at κ_I = 1)", loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    top = 0
    for fam in FAMILY:
        xs = [e["analytic_mean_rule"] / (2 if lane_of[e["group"]] else 1) for e in E if fam_of[e["group"]] == fam]
        ys = [e["horn"] / (2 if lane_of[e["group"]] else 1) for e in E if fam_of[e["group"]] == fam]
        top = max([top, *xs, *ys])
        ax.scatter(xs, ys, s=40, color=COLOR[fam], edgecolor="white", linewidth=1.5, label=FAMILY[fam], zorder=3)
    ax.plot([0, top + 2], [0, top + 2], color=NEUTRAL, lw=1, ls="--")
    ax.set_xlabel("analytic count at κ_I = 1 (null-mean rule, k units)")
    ax.set_ylabel("split-half count (half mean vs half difference, k units)")
    ax.set_title("Dimensions above noise: analytic against empirical", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_complexity(plt, R, path):
    nulls = {n["group"]: n for n in R["nulls"]["selected"]}
    rep = {g["group"]: g for g in R["replication"]["groups"]}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = (("Above the largest noise value (D3, max rule)", lambda g: nulls[g["group"]]["max_rule"]),
              ("Above same-index noise (D3, Horn; overcounts)", lambda g: nulls[g["group"]]["horn"]),
              ("Reproduced across halves (D4, min cos² ≥ 0.5)", lambda g: rep[g["group"]]["reproducible_rank"]))
    for ax, (title, value) in zip(axes, panels):
        M = np.full((5, 5), np.nan)
        for g in R["structure"]["groups"]:
            a, b = _roles(g["name"])
            v = value(g) / (2 if g["lane"] else 1)
            if g["block"] == "lane":
                M[a, a] = v
            elif g["block"] == "cross_role":
                M[a, b] = v
            else:
                M[b, a] = v
        ax.imshow(np.nan_to_num(M, nan=0), cmap=_blues(), vmin=0, vmax=max(np.nanmax(M), 1))
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{M[i, j]:g}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > np.nanmax(M) * 0.6 else INK)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(ROLES)
        ax.set_yticklabels(ROLES)
        ax.grid(False)
        ax.set_title(title, loc="left")
    fig.suptitle("Structural complexity by role pair, in coordinates per champion (lane rank / 2). Diagonal: lanes. "
                 "Above: enemy (row role vs column role). Below: allies.", x=0.01, ha="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def _roles(name: str) -> tuple[int, int]:
    words = name.replace(" vs enemy ", " ").replace(" with ", " ").replace(" lane", "").split()
    idx = [ROLES.index(w) for w in words]
    return idx[0], idx[-1]


def fig_energy_vs_prediction(plt, R, path, k=8):
    P = R["predictive"]["methods"]["unweighted"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for fam in FAMILY:
        xs, ys = [], []
        for g in fam_groups(R, fam):
            r = min(int(2 * k if g["lane"] else k), len(g["shares"]) - 1)
            c0 = P["0"]["groups"][str(g["group"])]["value"]
            ck = P[str(k)]["groups"][str(g["group"])]["value"]
            if c0 <= 0:
                continue
            xs.append(g["shares"][r])
            ys.append(1 - ck / c0)
        ax.scatter(xs, ys, s=40, color=COLOR[fam], edgecolor="white", linewidth=1.5, label=FAMILY[fam], zorder=3)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.set_xlabel(f"share of squared coefficients kept at k = {k} (unweighted)")
    ax.set_ylabel(f"share of the group's validation value kept at k = {k}")
    ax.set_title("Reconstruction against prediction, one point per group", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_regularization(plt, R, path):
    K = R["nulls"]["kappa"]
    order = [lab for lab in ("16", "4", "1", "1/2", "1/4") if lab in K or lab == "1/2"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, fam in zip(axes, FAMILY):
        ids = [g["group"] for g in fam_groups(R, fam)]
        for color, lab in zip(BLUES[2:], order):
            groups = R["nulls"]["selected"] if lab == "1/2" else K[lab]["groups"]
            spec = np.median([np.array(groups[i]["singular_values"][:32]) / groups[i]["singular_values"][0] for i in ids], axis=0)
            ax.plot(np.arange(1, 33), spec, color=color, label=f"κ_I = {lab}")
        ax.set_yscale("log")
        ax.set_title(FAMILY[fam], loc="left")
        ax.set_xlabel("singular value index i")
    axes[0].set_ylabel("σ_i / σ_1, median over groups")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Spectral shape under heavier (κ_I = 16) to lighter (κ_I = 1/4) interaction penalties", x=0.01, ha="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- report


def verdicts(R) -> dict:
    nulls = {n["group"]: n for n in R["nulls"]["selected"]}
    lane = [nulls[g]["horn"] / 2 for g in range(5)]
    cross = [nulls[g]["horn"] for g in range(5, 15)]
    ml, mc = float(np.median(lane)), float(np.median(cross))
    hm1 = "supported" if ml > mc else "refuted" if ml < mc else "unresolved"
    out = {"HM1": {"lane_counts_k": lane, "cross_counts": cross, "lane_median": ml, "cross_median": mc, "verdict": hm1}}
    if "replication" in R:
        lead = [g["leading_cos2"] for g in R["replication"]["groups"]]
        n = int(sum(v >= 0.5 for v in lead))
        out["HM2"] = {"leading_cos2": lead, "groups_at_least_half": n,
                      "verdict": "supported" if n >= 20 else "refuted" if n < 10 else "unresolved"}
    e = R["predictive"]["methods"]["weighted"]["8"]["all"]
    v, lo, hi = x1000(e)
    out["HM3"] = {"cost": v, "low": lo, "high": hi,
                  "verdict": "supported" if lo > 0.2 and hi < 1.0 else "refuted" if hi < 0.2 or lo > 1.0 else "unresolved"}
    return out


def table_groups(R) -> list[str]:
    nulls = {n["group"]: n for n in R["nulls"]["selected"]}
    W = {w["group"]: w for w in R["weighted"]["groups"]}
    P = R["predictive"]["methods"]
    rep = {g["group"]: g for g in R.get("replication", {}).get("groups", [])}
    lines = ["*Ranks, not k: a lane's rank is 2k. Shares and costs are at k (lane rank 2k).*", "",
             "| Group | Champions (rows × cols) | Seen cells | Cells ≥ 100 games | λ | Rank above noise (Horn / max rule) | "
             "Reproduced rank | Leading cos² | Share kept k=4 / 16 | Weighted share k=4 / 16 | Cost k=0 | Cost k=4 | Cost k=16 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in R["structure"]["groups"]:
        i = g["group"]
        sh = g["share_at_k"]
        wr = W[i]["ranks"]
        c = {k: x1000(P["weighted"][str(k)]["groups"][str(i)])[0] for k in (0, 4, 16) if str(k) in P["weighted"]}
        r = rep.get(i, {})
        lines.append(f"| {g['name']} | {g['rows']} × {g['cols']} | {g['cells_seen']:,} | {g['cells_100']:,} | {g['lambda']:.0f} | "
                     f"{nulls[i]['horn']} / {nulls[i]['max_rule']} | {r.get('reproducible_rank', '')} | "
                     f"{r.get('leading_cos2', float('nan')):.2f} | {sh.get('4', 0):.2f} / {sh.get('16', 0):.2f} | "
                     f"{wr.get('4', {}).get('weighted_share', float('nan')):.2f} / {wr.get('16', {}).get('weighted_share', float('nan')):.2f} | "
                     f"{c.get(0, float('nan')):.3f} | {c.get(4, float('nan')):.3f} | {c.get(16, float('nan')):.3f} |")
    return lines


def markdown(R, figs: list[str]) -> str:
    V = verdicts(R)
    P = R["predictive"]
    L = [f"# M5.0 results: SVD and interaction-structure diagnostics",
         "",
         f"*Generated by `python -m scripts.q1_4.svd_report` from `svd.json` (LR3 fit `{R['lr3']['key']}`, "
         f"{R['train_games']:,} training and {R['validation_games']:,} validation games). Exploratory except HM1 to HM3 "
         f"(docs/research/Q1.4_M5.md §8.4). Costs are the compressed model's validation log loss minus LR3's, nats × 10⁻³, "
         f"with player-clustered 95% intervals. The interpretation is in docs/research/Q1.4_M5.md, checkpoint B report.*", "",
         "## Stage forecasts judged at checkpoint B", "",
         f"- **HM1** {V['HM1']['verdict']}: lane median {V['HM1']['lane_median']:g} coordinates against cross-role median "
         f"{V['HM1']['cross_median']:g} (lane counts {V['HM1']['lane_counts_k']}, cross-role counts {V['HM1']['cross_counts']}).",
         ]
    if "HM2" in V:
        L.append(f"- **HM2** {V['HM2']['verdict']}: {V['HM2']['groups_at_least_half']} of 25 groups have a leading split-half "
                 f"squared cosine of at least 0.5.")
    L += [f"- **HM3** {V['HM3']['verdict']}: weighted compression of all tables at k = 8 costs {V['HM3']['cost']:.3f} "
          f"[{V['HM3']['low']:.3f}, {V['HM3']['high']:.3f}] × 10⁻³.", "",
          "## Per-group summary", "", *table_groups(R), "",
          "## Compression costs by class", "",
          "| k | Weighted, lane | Weighted, cross-role | Weighted, ally | Weighted, all | Unweighted, all |", "|---|---|---|---|---|---|"]
    for k in ks(P["methods"]["weighted"]):
        w = P["methods"]["weighted"][str(k)]
        u = P["methods"]["unweighted"][str(k)]
        L.append(f"| {k} | {fmt(w['classes']['lane'])} | {fmt(w['classes']['cross_role'])} | {fmt(w['classes']['ally'])} | "
                 f"{fmt(w['all'])} | {fmt(u['all'])} |")
    L += ["", "## Training-loss change of compressing all tables (D2), nats × 10⁻³", "",
          "| Method | k | Exact | First-order term | Second-order term | Sum of the two |", "|---|---|---|---|---|---|"]
    for method, rows in P["training_loss_change"].items():
        for k in ks(rows):
            r = rows[str(k)]
            L.append(f"| {method} | {k} | {r['exact'] * 1e3:.4f} | {r['first_order'] * 1e3:.4f} | {r['second_order'] * 1e3:.4f} | "
                     f"{(r['first_order'] + r['second_order']) * 1e3:.4f} |")
    L += ["", "## Gauge variants of compressing all tables (truncation without free main effects), cost × 10⁻³", "",
          "| k | Cell-count gauge | Raw coefficients | Uniform main effects removed (primary) |", "|---|---|---|---|"]
    gv = P["gauge_variants"]
    for k in ks(gv["raw"]):
        L.append(f"| {k} | {fmt(gv['cell_count_gauge'][str(k)])} | {fmt(gv['raw'][str(k)])} | {fmt(P['methods']['unweighted'][str(k)]['all'])} |")
    if "refits" in R:
        L += ["", "## Strength refits with compressed tables fixed (D5)", "",
              "| Fit | Passes | Plug-in cost | Refit cost | Refit gain |", "|---|---|---|---|---|"]
        for key, r in R["refits"]["refits"].items():
            L.append(f"| {r['method']} k={r['k']} | {r['passes']:.0f} | {fmt(r['plug_in_cost'])} | {fmt(r['refit_cost'])} | "
                     f"{fmt(r['refit_gain_over_plug_in'])} |")
    if "replication" in R:
        L += ["", "## Noise-floor calibration (D3b, exploratory), ranks", "",
              "Half mean against half difference for each split-half key (median of 3), and the analytic null of the κ_I = 1 "
              "fit, which has the same per-cell noise variance to first order. Analytic counts stop at 64.", "",
              "| Group | Empirical Horn | Empirical max rule | Analytic Horn, 95% | Analytic, null mean | Analytic max rule | "
              "Noise ratio, top | Noise ratio, median of 32 |", "|---|---|---|---|---|---|---|---|"]
        for e in R["replication"]["empirical_noise"]:
            if "ratio_to_analytic_null" not in e:
                continue
            L.append(f"| {R['structure']['groups'][e['group']]['name']} | {e['horn']:g} | {e['max_rule']:g} | {e['analytic_horn']} | "
                     f"{e['analytic_mean_rule']} | {e['analytic_max_rule']} | {e['top_ratio_to_analytic_null']:.2f} | "
                     f"{e['median_ratio_to_analytic_null']:.2f} |")
        L += ["", "## Residual tails (D9, exploratory), cells with at least 1,000 games", "",
              "| Group | Cells | Rank, k = 8 | Mean residual² / analytic noise | Excess kurtosis | Robust \\|z\\| > 3 | Robust \\|z\\| > 4 | "
              "Horn rank | Mean residual² / noise | Excess kurtosis |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t in R["replication"]["tails"]:
            a, b = t["k8"], t["noise_floor_rank"]
            L.append(f"| {R['structure']['groups'][t['group']]['name']} | {a['cells']:,} | {a['rank']} | {a['residual_to_noise_ratio']:.2f} | "
                     f"{a['excess_kurtosis']:.2f} | {a['beyond_3']:.4f} | {a['beyond_4']:.4f} | {b['rank']} | "
                     f"{b['residual_to_noise_ratio']:.2f} | {b['excess_kurtosis']:.2f} |")
    L += ["", "## Figures", ""] + [f"![{f}](figures/{f})" for f in figs]
    hard = R["hard"]
    L += ["", f"## Hard checks: {sum(not h['ok'] for h in hard)} of {len(hard)} failed", ""]
    L += [f"- {'FAIL' if not h['ok'] else 'ok'}: {h['check']}: {h['value']}" for h in hard]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    m5 = args.out / ("m5_smoke" if args.smoke else "m5")
    full = json.loads((m5 / "svd.json").read_text(encoding="utf-8"))
    R = {**full["stages"], **{k: full[k] for k in ("lr3", "train_games", "validation_games", "hard", "names")}}
    plt = setup_style()
    figdir = m5 / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    figs = []

    def save(name, fn, *a):
        fn(plt, R, figdir / name, *a)
        figs.append(name)

    for fam in FAMILY:
        save(f"spectra_{fam}.png", fig_spectra, fam)
    save("shares.png", fig_shares)
    save("weighted_vs_unweighted.png", fig_weighted_vs_unweighted)
    save("predictive_by_class.png", fig_predictive)
    save("predictive_by_group.png", fig_predictive_groups)
    save("energy_vs_prediction.png", fig_energy_vs_prediction)
    save("regularization.png", fig_regularization)
    if "replication" in R:
        save("reproducibility.png", fig_reproducibility)
        save("alignment.png", fig_alignment)
        save("tails.png", fig_tails)
        save("noise_calibration.png", fig_noise_calibration)
        save("complexity.png", fig_complexity)
    (m5 / "svd.md").write_text(markdown(R, figs), encoding="utf-8")
    (m5 / "verdicts.json").write_text(json.dumps(verdicts(R), indent=1), encoding="utf-8")
    print(f"wrote {m5 / 'svd.md'} and {len(figs)} figures")


if __name__ == "__main__":
    main()
