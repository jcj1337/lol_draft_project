"""Checkpoint D's research report (docs/research/Q1.4_M5.md §7.2 to §7.6, §8.3, C21.8) from the JSON records that
scripts.q1_4.m5_d, m5_eval and m5_m53 write. It reads no data, refits nothing and loads no fitted arrays, so the report
regenerates without retraining.

    python -m scripts.q1_4.m5_report [--out outputs/q1_4] [--smoke] [--names NAME,...] [--dest DIR]

Each stage's record is the newest <out>/m5/d/stages/*/<stage>.json by its finished_at (m5_smoke/ with --smoke), or the
newest among the --names given. The run record <name>.json beside stages/ supplies devices, hard checks and memory.

Writes <dest>/report.md (default <out>/m5/d/report/), tables/<name>.json and .csv behind every markdown table and
figure, and figures/<name>.png when matplotlib imports (Agg backend, imported only when the figures are drawn). Every
rendered value comes from a record. A stage or key the records lack prints a "Not available" line or cell; a null in
a record prints "n/a". Gains are in nats x 10^-3: "A - B" is B's mean validation log loss minus A's, positive when A
is better, with the multiway player-clustered 95% interval the record carries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Callable, NamedTuple

from scripts.q1_4.report import group_name
from src.logistic import GROUPS

STAGES = ("pilot", "m51_sweep", "m51_select", "m51_seeds", "halves_m51", "residual_diagnostic", "hc_path", "hf",
          "halves_hybrid", "evaluate", "m53")
FITTED = ("LR3", "M5.1", "M5.2", "M5.2F")
MAIN_PAIRS = ("M5.1 - LR3", "M5.2 - LR3", "M5.2F - M5.1")
DEFINITIONS = ("R-svd", "R-w", "R-diff", "R-HC", "R-HF")
FAMILY = {"M51": "M5.1", "M52": "M5.2", "M52F": "M5.2F"}
TAILS = ("0.55", "0.6", "0.65", "0.7")
NA, NOT_AVAILABLE = "n/a", "not available"
CALIBRATION_MISS = 0.02

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
MARKERS = ("o", "s", "^", "D", "v")
DIVERGING = ("#1757ac", "#84b9f3", "#efefef", "#f59a9b", "#c22d2e")
STYLE = {"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left", "text.color": INK,
         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
         "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
         "savefig.bbox": "tight", "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "axes.formatter.useoffset": False,
         "axes.axisbelow": True}


class Missing(Exception):
    """A record or key the report needs is not in the records."""


class _Absent:
    def __repr__(self):
        return "ABSENT"


ABSENT = _Absent()
BLANK = ""


def get(o, *path, what: str = "the record"):
    for i, k in enumerate(path):
        try:
            o = o[k]
        except (KeyError, IndexError, TypeError):
            raise Missing(f"{what} has no `{'.'.join(map(str, path[:i + 1]))}`") from None
    return o


def opt(o, *path):
    """The value at path, or ABSENT when the record lacks it (rendered "not available", never a number)."""
    try:
        return get(o, *path)
    except Missing:
        return ABSENT


# Records.

class Origin(NamedTuple):
    name: str
    path: Path
    finished_at: str | None


class Records(NamedTuple):
    """Every stage record found (stage -> dict), where each came from, and the run record of each name used (without
    its copy of the stages; None when absent)."""
    root: Path
    names: tuple | None
    stages: dict
    origin: dict
    runs: dict
    smoke_dir: bool = False

    def need(self, stage: str, *path):
        if stage not in self.stages:
            raise Missing(f"no {stage} stage record under {(self.root / 'stages').as_posix()}")
        return get(self.stages[stage], *path, what=f"the {stage} record")

    def source(self, stage: str, key: str = "") -> str:
        o = self.origin.get(stage)
        where = f"`{o.path.relative_to(self.root).as_posix()}`" if o else "(missing)"
        return f"{stage} record {where}" + (f", key `{key}`" if key else "")

    @property
    def smoke(self) -> bool:
        return self.smoke_dir or any(bool(r and r.get("smoke")) for r in self.runs.values())


def stage_dir(out: Path, smoke: bool) -> Path:
    return out / ("m5_smoke" if smoke else "m5") / "d"


def discover(root: Path, names: tuple | None = None, smoke: bool = False) -> Records:
    """The newest record of each stage by finished_at among the stage folders (all, or names), ties to the first
    folder in name order, and the run records of the names that supplied a stage."""
    base = root / "stages"
    if names:
        folders = [base / n for n in names]
    else:
        folders = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    stages, origin = {}, {}
    for stage in STAGES:
        best = None
        for folder in folders:
            path = folder / f"{stage}.json"
            if not path.is_file():
                continue
            r = json.loads(path.read_text(encoding="utf-8"))
            when = r.get("finished_at") or ""
            if best is None or when > best[0]:
                best = (when, folder.name, path, r)
        if best is not None:
            stages[stage] = best[3]
            origin[stage] = Origin(best[1], best[2], best[0] or None)
    runs = {}
    for name in sorted({o.name for o in origin.values()} | set(names or ())):
        path = root / f"{name}.json"
        if path.is_file():
            r = json.loads(path.read_text(encoding="utf-8"))
            r.pop("stages", None)
            runs[name] = r
        else:
            runs[name] = None
    return Records(root, tuple(names) if names else None, stages, origin, runs, smoke)


# Cell formats. Each handles ABSENT ("not available") and a null or non-finite value ("n/a").

def _fmt(fn: Callable) -> Callable:
    def f(x):
        if x is ABSENT:
            return NOT_AVAILABLE
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return NA
        if isinstance(x, str) and x == BLANK:
            return BLANK
        return fn(x)
    return f


def fixed(digits: int, scale: float = 1.0) -> Callable:
    return _fmt(lambda x: f"{x * scale:.{digits}f}")


def sig(digits: int) -> Callable:
    return _fmt(lambda x: f"{x:.{digits}g}")


def sci(digits: int = 2) -> Callable:
    return _fmt(lambda x: f"{x:.{digits}e}")


def _text(x) -> str:
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, list):
        return ", ".join(map(str, x)) if x else "none"
    return str(x)


text = _fmt(_text)
count = _fmt(lambda x: f"{x:,.0f}")
upper_bound = lambda x: "no upper bound" if x is None else count(x)
check_value = _fmt(lambda x: f"{x:.4g}" if isinstance(x, float) else _text(x))
auto = _fmt(lambda x: _text(x) if isinstance(x, (bool, str, list, dict)) else f"{x:,}" if isinstance(x, int) else f"{x:.10g}")


def interval(digits: int = 3, scale: float = 1e3) -> Callable:
    num = fixed(digits, scale)
    return _fmt(lambda e: f"{num(e.get('value', ABSENT))} [{num(e.get('low', ABSENT))}, {num(e.get('high', ABSENT))}]")


def short(n: int = 80) -> Callable:
    return _fmt(lambda x: _text(x)[:n])


def exponent(e) -> str:
    """2**e as a plain number or fraction: -2 reads 1/4, -1.5 reads 2^-1.5."""
    if e is None or e is ABSENT:
        return NA
    if float(e) != int(e):
        return f"2^{e:g}"
    e = int(e)
    return str(2 ** e) if e >= 0 else f"1/{2 ** -e}"


# Tables and the report.

class Col(NamedTuple):
    key: str
    header: str
    fmt: Callable = text


class Table(NamedTuple):
    name: str
    cols: tuple
    rows: list
    source: str


def _clean(v):
    if v is ABSENT:
        return None
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items() if x is not ABSENT}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _flat(row: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in row.items():
        if v is ABSENT:
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(_clean(v))
        else:
            out[key] = "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else v
    return out


def markdown(t: Table) -> str:
    def cell(c: Col, row: dict) -> str:
        return c.fmt(row.get(c.key, ABSENT)).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(c.header.replace("|", "\\|") for c in t.cols) + " |", "|" + "---|" * len(t.cols)]
    return "\n".join(lines + ["| " + " | ".join(cell(c, r) for c in t.cols) + " |" for r in t.rows])


def pyplot():
    """matplotlib.pyplot on the Agg backend, or None when matplotlib is not installed (CI has none)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


class Report:
    """The markdown lines, the tables behind them and the figures drawn from those tables."""

    def __init__(self, rec: Records, dest: Path, plt):
        self.rec, self.dest, self.plt = rec, dest, plt
        self.lines: list[str] = []
        self.tables: dict[str, Table] = {}
        self.figures: dict[str, str] = {}
        self.unavailable: list[str] = []

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)

    def part(self, what: str, fn: Callable) -> None:
        try:
            fn()
        except Missing as e:
            self.unavailable.append(f"{what}: {e}")
            self.add(f"Not available: {what}. {str(e)[0].upper() + str(e)[1:]}.", "")

    def table(self, t: Table, show: bool = True) -> Table:
        if t.name in self.tables:
            raise ValueError(f"table {t.name} registered twice")
        self.tables[t.name] = t
        if show:
            self.add(markdown(t), "", f"Source: {t.source}. Data: `tables/{t.name}.csv`.", "")
        return t

    def figure(self, name: str, title: str, t: Table, draw: Callable) -> None:
        if t.name not in self.tables:
            self.table(t, show=False)
        caption = f"*Figure: {title}. Source: {t.source}. Data: `tables/{t.name}.csv`.*"
        if self.plt is None:
            self.figures[name] = "not rendered: matplotlib is not installed"
            self.add(caption, "", f"Not rendered: matplotlib is not installed. The table `tables/{t.name}.csv` holds its values.", "")
            return
        import matplotlib
        with matplotlib.rc_context(STYLE):
            fig = draw(self.plt, t.rows)
            if fig is None:
                self.figures[name] = "not rendered: the records hold no defined values to plot"
                self.add(caption, "", "Not rendered: the records hold no defined values to plot.", "")
                return
            if self.rec.smoke:
                fig.text(0.99, 0.995, "SMOKE RUN: not a result", ha="right", va="top", fontsize=9, color="#c22d2e", weight="bold")
            path = self.dest / "figures" / f"{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=150)
            self.plt.close(fig)
        self.figures[name] = "rendered"
        self.add(f"![{title}](figures/{name}.png)", "", caption, "")

    def write(self) -> list[Path]:
        written = []
        tdir = self.dest / "tables"
        tdir.mkdir(parents=True, exist_ok=True)
        for t in self.tables.values():
            j = tdir / f"{t.name}.json"
            j.write_text(json.dumps({"name": t.name, "source": t.source, "columns": [{"key": c.key, "header": c.header} for c in t.cols],
                                     "rows": [_clean(r) for r in t.rows]}, indent=1), encoding="utf-8")
            flat = [_flat(r) for r in t.rows]
            keys = list(dict.fromkeys([c.key for c in t.cols if any(c.key in f for f in flat)] + [k for f in flat for k in f]))
            c = tdir / f"{t.name}.csv"
            with c.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(flat)
            written += [j, c]
        md = self.dest / "report.md"
        md.write_text("\n".join(self.lines).rstrip() + "\n", encoding="utf-8")
        return [md] + written


# Shared table builders.

def est_ok(e) -> bool:
    return isinstance(e, dict) and all(isinstance(e.get(k), (int, float)) and math.isfinite(e.get(k)) for k in ("value", "low", "high"))


def position(e, eps) -> str | _Absent:
    """Where a paired interval lies against the band (-eps, eps)."""
    if not est_ok(e) or not isinstance(eps, (int, float)):
        return ABSENT
    lo, hi = e["low"], e["high"]
    if lo >= eps:
        return "at or above +ε"
    if hi <= -eps:
        return "at or below -ε"
    if -eps < lo and hi < eps:
        return "inside (-ε, ε)"
    return "overlaps ±ε"


def paired_table(name: str, paired: dict, eps, source: str, keep: Callable[[str], bool]) -> Table:
    rows = [{"comparison": k, "estimate": e, "se": opt(e, "se"), "position": position(e, eps)} for k, e in paired.items() if keep(k)]
    return Table(name, (Col("comparison", "Comparison A - B"), Col("estimate", "B − A log loss (10⁻³ nats) [95% CI]", interval(3)),
                        Col("se", "SE (10⁻³ nats)", fixed(3, 1e3)), Col("position", "Interval against ±ε")), rows, source)


def readout_table(name: str, readouts: dict, source: str) -> Table:
    rows = [{"hypothesis": k, "estimate": opt(r, "estimate"), "readout": opt(r, "readout"), "rule": opt(r, "rule"),
             "status": opt(r, "status")} for k, r in readouts.items()]
    return Table(name, (Col("hypothesis", "Hypothesis"), Col("estimate", "Estimate (10⁻³ nats) [95% CI]", interval(3)),
                        Col("readout", "Validation readout"), Col("rule", "Rule"), Col("status", "Status")), rows, source)


def config_parts(key: str) -> dict:
    """The family and exponents of a configuration key such as M52F_k8_F+3_R-4_S-2 or M52_R-1_T-1.5_S+0."""
    family, *tokens = str(key).split("_")
    out = {"family": FAMILY.get(family, family)}
    for t in tokens:
        if m := re.fullmatch(r"k(\d+)", t):
            out["k"] = int(m.group(1))
        elif m := re.fullmatch(r"([FSRT])([+-]\d+(?:\.5)?)", t):
            v = float(m.group(2))
            out[{"F": "eF", "S": "eS", "R": "eR", "T": "eT"}[m.group(1)]] = int(v) if v == int(v) else v
    return out


def step_rows(steps: list, family: str) -> list:
    """Selection steps as rows: a choice among candidates, an adoption test, or §3.6's parsimony rule."""
    def cfg(c):
        return c if isinstance(c, str) else ", ".join(f"{k} {v:+d}" for k, v in c.items()) if isinstance(c, dict) else str(c)
    rows = []
    for s in steps:
        row = {"family": family, "step": opt(s, "step"), "margin": opt(s, "margin"), "validation": BLANK, "gain": BLANK, "threshold": BLANK}
        if "by_k" in s:
            row.update(outcome=f"chose {cfg(s.get('chosen'))} (best {cfg(s.get('best'))})", validation=opt(s, "best_validation"),
                       threshold=opt(s, "threshold"))
        elif "candidates" in s:
            cands, vals = s["candidates"], s.get("validation") or []
            chosen = s.get("chosen", ABSENT)
            i = cands.index(chosen) if chosen in cands else None
            row.update(outcome=f"chose {cfg(chosen)} of {len(cands)}", validation=vals[i] if i is not None and i < len(vals) else ABSENT)
        else:
            row.update(outcome=f"{cfg(s.get('candidate'))} over {cfg(s.get('base'))}: {'adopted' if s.get('adopted') else 'not adopted'}",
                       gain=opt(s, "gain"), threshold=opt(s, "threshold"))
        rows.append(row)
    return rows


STEP_COLS = (Col("family", "Family"), Col("step", "Step"), Col("outcome", "Outcome"),
             Col("validation", "Validation of the choice (nats)", fixed(10)), Col("gain", "Gain (10⁻³ nats)", fixed(4, 1e3)),
             Col("threshold", "Threshold (10⁻³ nats)", fixed(4, 1e3)), Col("margin", "Decision margin (nats)", sci(1)))


def fit_rows(fits: list, scope: str) -> list:
    return [{"scope": scope, **config_parts(f.get("config") or f.get("key", "")), "config": opt(f, "config"), "key": opt(f, "key"),
             "mode": opt(f, "mode"), "device": opt(f, "device"), "passes": opt(f, "passes"), "seconds": opt(f, "seconds"),
             "validation": opt(f, "validation"), "f_per_game": opt(f, "f_per_game")} for f in fits]


def above_best(rows: list, by: Callable) -> None:
    """Adds each row's validation loss minus the best in its group (by), for plotting on a common base."""
    best = {}
    for r in rows:
        if isinstance(r.get("validation"), (int, float)):
            g = by(r)
            best[g] = min(best.get(g, math.inf), r["validation"])
    for r in rows:
        v = r.get("validation")
        r["above_best"] = v - best[by(r)] if isinstance(v, (int, float)) else None


def stage_fits(rec: Records) -> list:
    """Every fit summary in the stage records, one per (scope, key), with its family, device and effort."""
    found = {}

    def add(f, scope):
        if isinstance(f, dict) and f.get("key"):
            found.setdefault((scope, f["key"]), {"scope": scope, "family": config_parts(f.get("config") or f["key"])["family"],
                                                  "key": f["key"], "device": f.get("device"), "passes": f.get("passes"),
                                                  "seconds": f.get("seconds")})

    def collect(r: dict, scope: str):
        for k in ("m51_sweep", "m51_select", "hf"):
            for f in (r.get(k) or {}).get("fits") or []:
                add(f, scope)
        for f in (r.get("hc_path") or {}).get("path") or []:
            add(f, scope)
        add((r.get("hc_path") or {}).get("final"), scope)
        for f in ((r.get("m51_seeds") or {}).get("runs") or {}).values():
            add(f, scope)
        for f in (((r.get("hf") or {}).get("seeds") or {}).get("runs") or {}).values():
            add(f, scope)
        for h in ((r.get("halves_m51") or {}).get("halves") or {}).values():
            add(h.get("fit"), h.get("scope", f"{scope}_half"))
        for h in ((r.get("halves_hybrid") or {}).get("halves") or {}).values():
            add(h.get("hc"), h.get("scope", f"{scope}_half"))
            add(h.get("hf"), h.get("scope", f"{scope}_half"))

    collect({k: v for k, v in rec.stages.items() if k != "pilot"}, "full")
    if "pilot" in rec.stages:
        collect(rec.stages["pilot"], rec.stages["pilot"].get("scope", "pilot"))
    return list(found.values())


def hard_checks(rec: Records) -> list:
    seen, out = set(), []

    def add(name, kind, h):
        key = (name, h.get("check"), h.get("ok"))
        if key not in seen:
            seen.add(key)
            out.append({"record": name, "in": kind, "check": opt(h, "check"), "value": opt(h, "value"),
                        "expected": opt(h, "expected"), "ok": bool(h.get("ok"))})
    for name, run in rec.runs.items():
        for h in (run or {}).get("hard") or []:
            add(name, "run record", h)
    for stage, r in rec.stages.items():
        for h in r.get("hard") or []:
            add(rec.origin[stage].name, f"{stage} record", h)
    return out


# Figures. Each draws from its table's rows and returns the figure, or None when nothing is plottable.

def draw_intervals(label: str, key: str, title: str, xlabel: str, refs: tuple = ()) -> Callable:
    def draw(plt, rows):
        pts = [(r[label], r[key]) for r in rows if est_ok(r.get(key))]
        if not pts:
            return None
        fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(pts) + 1.6))
        ys = list(range(len(pts)))[::-1]
        for y, (_, e) in zip(ys, pts):
            ax.plot([e["low"] * 1e3, e["high"] * 1e3], [y, y], color=SERIES[0], lw=2, solid_capstyle="round")
            ax.plot(e["value"] * 1e3, y, "o", color=SERIES[0], ms=7, mec="white", mew=1.5, zorder=3)
        ax.axvline(0, color=AXIS, lw=1, zorder=1)
        for x, name in refs:
            ax.axvline(x * 1e3, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.text(x * 1e3, -0.65, f" {name} " , color=MUTED, fontsize=8, va="bottom", ha="left" if x > 0 else "right")
        ax.set_yticks(ys)
        ax.set_yticklabels([p[0] for p in pts])
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(pts) - 0.1)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        return fig
    return draw


def draw_rank_curve(plt, rows):
    scopes = [s for s in ("full", "pilot") if any(r["scope"] == s and isinstance(r.get("above_best"), (int, float)) for r in rows)]
    if not scopes:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, s in enumerate(scopes):
        pts = sorted((r["k"], r["above_best"] * 1e3) for r in rows if r["scope"] == s and isinstance(r.get("above_best"), (int, float)))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], marker=MARKERS[i], mec="white", mew=1.5,
                label="full training fold" if s == "full" else "500k pilot")
    ax.set_xscale("log", base=2)
    ks = sorted({r["k"] for r in rows})
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("coordinates per champion k (rank k, 2k for lanes)")
    ax.set_ylabel("validation log loss above the scope's best (10⁻³ nats)")
    ax.set_title("M5.1 rank curve at κ_F = 8")
    ax.legend()
    return fig


def draw_regularization(plt, rows):
    panels = (("M5.1", "eF", "k", "κ_F", lambda r: r.get("eS") == 0), ("M5.2", "eT", "eR", "κ_τ", lambda r: True),
              ("M5.2F", "eR", None, "κ_R", lambda r: True))
    present = [p for p in panels if any(r["family"] == p[0] and r["scope"] == "full" and isinstance(r.get("above_best"), (int, float)) for r in rows)]
    if not present:
        return None
    fig, axes = plt.subplots(1, len(present), figsize=(4.3 * len(present), 3.8), squeeze=False)
    for ax, (fam, x, line, label, keep) in zip(axes[0], present):
        sel = [r for r in rows if r["family"] == fam and r["scope"] == "full" and keep(r) and isinstance(r.get("above_best"), (int, float))
               and r.get(x) is not None]
        groups = sorted({r.get(line) for r in sel}, key=lambda v: (v is None, v)) if line else [None]
        groups = [g for g in groups if sum(1 for r in sel if r.get(line) == g) >= 2] or groups[:1]
        for i, g in enumerate(groups[:len(SERIES)]):
            pts = sorted((r[x], r["above_best"] * 1e3) for r in sel if line is None or r.get(line) == g)
            name = None if line is None else (f"k = {g}" if line == "k" else f"κ_R = {exponent(g)}")
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], marker=MARKERS[i], mec="white", mew=1.5, label=name)
        xs = sorted({r[x] for r in sel})
        ax.set_xticks(xs)
        ax.set_xticklabels([exponent(v) for v in xs], rotation=45 if len(xs) > 6 else 0)
        ax.set_xlabel(f"{label} (log scale)")
        ax.set_title(fam)
        if line is not None:
            ax.legend(fontsize=8)
    axes[0][0].set_ylabel("validation log loss above the family's best (10⁻³ nats)")
    fig.suptitle("Validation loss against each family's penalty multipliers", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def draw_small_multiples(plt, rows, kind: str):
    models = [m for m in FITTED if any(r["model"] == m for r in rows)]
    if not models:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.5), sharex=True, sharey=kind == "calibration", squeeze=False)
    for ax, m in zip(axes.flat, models):
        sel = [r for r in rows if r["model"] == m]
        if kind == "calibration":
            pts = [r for r in sel if all(isinstance(r.get(k), (int, float)) and math.isfinite(r[k]) for k in ("mean_q", "win_rate"))]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (6, 4)))
            for r in pts:
                if isinstance(r.get("wilson_low"), (int, float)) and isinstance(r.get("wilson_high"), (int, float)):
                    ax.plot([r["mean_q"]] * 2, [r["wilson_low"], r["wilson_high"]], color=SERIES[0], lw=1.2, alpha=0.6)
            ax.plot([r["mean_q"] for r in pts], [r["win_rate"] for r in pts], color=SERIES[0], marker="o", ms=5, mec="white", mew=1.2)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        else:
            pts = [r for r in sel if isinstance(r.get("games"), (int, float))]
            ax.bar([(r["from"] + r["to"]) / 2 for r in pts], [r["games"] for r in pts], width=[(r["to"] - r["from"]) * 0.85 for r in pts],
                   color=SERIES[0])
            ax.grid(axis="x", visible=False)
        ax.set_title(m)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("predicted blue win probability" if kind == "histogram" else "mean predicted blue win probability in the bin")
    for ax in axes[:, 0]:
        ax.set_ylabel("validation games" if kind == "histogram" else "observed blue win rate (95% Wilson interval)")
    title = ("Reliability on the validation fold (20 bins; dashed line: perfect calibration)" if kind == "calibration"
             else "Predicted win probability on the validation fold (50 bins)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def draw_convergence(plt, rows):
    fams = [f for f in ("M5.1", "M5.2", "M5.2F") if any(r["model"] == f and isinstance(r.get("gap"), (int, float)) and r["gap"] > 0 for r in rows)]
    if not fams:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, f in enumerate(fams):
        pts = [(r["passes"], r["gap"]) for r in rows if r["model"] == f and isinstance(r.get("gap"), (int, float)) and r["gap"] > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], marker=MARKERS[i], ms=4, label=f)
    ax.set_yscale("log")
    ax.set_xlabel("data passes")
    ax.set_ylabel("F per game minus the final F per game (nats)")
    ax.set_title("Convergence of the selected full-scale fits")
    ax.legend()
    return fig


def draw_runtime(plt, rows):
    pts = [r for r in rows if isinstance(r.get("seconds"), (int, float))]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(pts) + 1.4))
    ys = list(range(len(pts)))[::-1]
    ax.barh(ys, [r["seconds"] for r in pts], height=0.35, color=SERIES[0])
    for y, r in zip(ys, pts):
        ax.text(r["seconds"], y, f" {r['seconds']:,.1f} s", va="center", fontsize=8, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['family']}, {r['device']}, {r['scale']}" for r in pts])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("optimizer seconds, summed over fits")
    ax.set_title("Compute per family, device and scale")
    return fig


def draw_funnel(plt, rows):
    defs = [d for d in DEFINITIONS if any(r["definition"] == d and isinstance(r.get("median_abs"), (int, float)) and r["median_abs"] > 0
                                          for r in rows)]
    if not defs:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, d in enumerate(defs):
        pts = [(r["lo"], r["median_abs"]) for r in rows if r["definition"] == d and isinstance(r.get("median_abs"), (int, float))
               and r["median_abs"] > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], marker=MARKERS[i], mec="white", mew=1.2, label=d)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training games per cell (lower edge of the bin)")
    ax.set_ylabel("median |residual| (log-odds)")
    ax.set_title("Residual size against cell support, all groups pooled")
    ax.legend()
    return fig


def draw_agreement(plt, rows):
    from matplotlib.colors import LinearSegmentedColormap
    vals = {(r["a"], r["b"]): r.get("median_corr_z") for r in rows if r.get("min_games") == "1000"}
    if not any(isinstance(v, (int, float)) for v in vals.values()):
        return None
    n = len(DEFINITIONS)
    grid = [[math.nan] * n for _ in range(n)]
    for (a, b), v in vals.items():
        if a in DEFINITIONS and b in DEFINITIONS and isinstance(v, (int, float)):
            i, j = DEFINITIONS.index(a), DEFINITIONS.index(b)
            grid[i][j] = grid[j][i] = v
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    cmap.set_bad("#ffffff")
    im = ax.imshow([[v for v in row] for row in grid], cmap=cmap, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            v = grid[i][j]
            ax.text(j, i, "" if i == j else NA if not math.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if math.isfinite(v) and abs(v) > 0.6 else INK)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(DEFINITIONS)
    ax.set_yticklabels(DEFINITIONS)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="median over groups of the weighted z correlation")
    ax.set_title("Agreement between residual definitions (cells with at least 1,000 games)")
    return fig


def draw_examples(plt, rows):
    have = [d for d in DEFINITIONS if any(isinstance(opt(r, d, "z"), (int, float)) for r in rows)]
    if not rows or not have:
        return None
    fig, axes = plt.subplots(1, len(have), figsize=(2.3 * len(have) + 2.4, 0.32 * len(rows) + 1.6), sharex=True, sharey=True,
                             squeeze=False)
    ys = list(range(len(rows)))[::-1]
    for ax, d in zip(axes[0], have):
        for y, r in zip(ys, rows):
            z = opt(r, d, "z")
            if isinstance(z, (int, float)):
                q = bool(r.get("qualifies"))
                ax.plot(z, y, "o", ms=7, color=SERIES[0] if q else "#ffffff", mec=SERIES[0], mew=1.5)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(d)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("z = residual / SE")
    axes[0][0].set_yticks(ys)
    axes[0][0].set_yticklabels([r["label"] for r in rows])
    fig.suptitle("Named examples under each residual definition (hollow: fewer than 1,000 games)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def draw_efficiency(plt, rows):
    pts = [r for r in rows if est_ok(r.get("pilot")) or est_ok(r.get("full"))]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 0.7 * len(pts) + 1.6))
    ys = list(range(len(pts)))[::-1]
    for i, (key, name) in enumerate((("pilot", "500k pilot"), ("full", "full training fold"))):
        first = True
        for y, r in zip(ys, pts):
            e = r.get(key)
            if est_ok(e):
                yy = y + (0.12 if key == "pilot" else -0.12)
                ax.plot([e["low"] * 1e3, e["high"] * 1e3], [yy, yy], color=SERIES[i], lw=2)
                ax.plot(e["value"] * 1e3, yy, MARKERS[i], color=SERIES[i], ms=7, mec="white", mew=1.5, label=name if first else None)
                first = False
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["comparison"] for r in pts])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("B − A validation log loss (10⁻³ nats), 95% CI")
    ax.set_title("Gains at 500k games and at full scale")
    ax.legend()
    return fig


# Sections, in the report's order. Each writes its markdown and registers its tables and figures.

def section_provenance(rep: Report, rec: Records) -> None:
    failed = [h for h in hard_checks(rec) if not h["ok"]]
    if failed:
        rep.add("### Failed hard checks", "", f"{len(failed)} hard check(s) failed. A failed check stops the stages after it, so the "
                "results below are suspect until its cause is resolved.", "")
        rep.table(Table("failed_hard_checks", (Col("record", "Record"), Col("in", "Where"), Col("check", "Check"),
                                               Col("value", "Value", short()), Col("expected", "Expected", short())), failed,
                        "the `hard` lists of the run and stage records"))
    rep.add("### Records", "", "Each stage's record is the newest `stages/*/<stage>.json` under "
            f"`{rec.root.as_posix()}` by its `finished_at`" + (f", among the names {', '.join(rec.names)}" if rec.names else "")
            + ". Devices come from the run record of the same name.", "")
    rows = []
    for stage in STAGES:
        o = rec.origin.get(stage)
        run = rec.runs.get(o.name) if o else None
        rows.append({"stage": stage, "record": o.name if o else ABSENT,
                     "file": o.path.relative_to(rec.root).as_posix() if o else ABSENT,
                     "finished_at": (o.finished_at if o.finished_at else None) if o else ABSENT,
                     "device_requested": opt(run, "device_requested"), "device_actual": opt(run, "device_actual"),
                     "cpu_fallback": opt(run, "cpu_fallback"), "smoke": opt(run, "smoke"),
                     "experiment": None if opt(run, "experiment") is None else opt(run, "experiment", "id")})
    rep.table(Table("records", (Col("stage", "Stage"), Col("record", "Record name"), Col("finished_at", "Finished at"),
                                Col("device_requested", "Device requested"), Col("device_actual", "Device actual"),
                                Col("cpu_fallback", "CPU fallback"), Col("smoke", "Smoke"), Col("experiment", "Plan experiment")),
                    rows, "the stage folders and run records found"))
    missing = [s for s in STAGES if s not in rec.stages]
    if missing:
        rep.add(f"Stages without a record: {', '.join(missing)}. Their sections say what is not available.", "")
    fallback = [n for n, r in rec.runs.items() if r and r.get("cpu_fallback")]
    if fallback:
        rep.add(f"**CPU fallback.** The runs {', '.join(fallback)} asked for CUDA and ran on the CPU.", "")
    checks = hard_checks(rec)
    runs = [{"record": n, "run_record": r is not None, "checks": sum(1 for h in checks if h["record"] == n),
             "failed": sum(1 for h in checks if h["record"] == n and not h["ok"]), "skipped_stages": opt(r, "skipped_stages"),
             "seconds": opt(r, "run", "seconds"), "git_head": opt(r, "run", "code", "git_head"), "git_dirty": opt(r, "run", "code", "git_dirty")}
            for n, r in rec.runs.items()]
    rep.add("### Hard checks by record", "")
    rep.table(Table("hard_check_counts", (Col("record", "Record name"), Col("run_record", "Run record found"), Col("checks", "Hard checks", count),
                                          Col("failed", "Failed", count), Col("skipped_stages", "Skipped stages"),
                                          Col("git_head", "Git head", short(10)), Col("git_dirty", "Uncommitted changes")),
                    runs, "the run records' `hard`, `skipped_stages` and `run.code`, with the stage records' `hard`"))
    rep.table(Table("hard_checks", (Col("record", "Record"), Col("in", "Where"), Col("check", "Check"), Col("value", "Value", short()),
                                    Col("expected", "Expected", short()), Col("ok", "OK")), checks, "every hard check of the records"), show=False)
    tests = sorted({r["sources"]["test_outcomes"] for r in rec.runs.values() if r and isinstance(r.get("sources"), dict) and "test_outcomes" in r["sources"]})
    if tests:
        rep.add("**Test fold.** " + " ".join(tests), "")


def section_pilot(rep: Report, rec: Records) -> None:
    p = rec.need("pilot")
    rep.part("the pilot's scope", lambda: rep.add(
        f"The pilot fits every family on {rec.need('pilot', 'games'):,} training games of the nested subsample on key "
        f"{rec.need('pilot', 'subsample_key')}. Its LR3 is tuned on the same games by Q1.4's procedure, and no pilot value "
        "sets a full-scale value (§7.7).", ""))

    def lr3():
        lr = rec.need("pilot", "lr3")
        exps = get(lr, "exps", what="the pilot record's lr3")
        rows = [{"quantity": "selected LR3", "value": opt(lr, "key")},
                {"quantity": "penalty exponents of 2 (S, L, X, A)", "value": ", ".join(f"{k} {v:+d}" for k, v in exps.items())},
                {"quantity": "configurations tried, LR1", "value": opt(lr, "configurations", "LR1")},
                {"quantity": "configurations tried, LR3", "value": opt(lr, "configurations", "LR3")},
                {"quantity": "validation log loss (nats)", "value": opt(lr, "validation")},
                {"quantity": "training objective per game (nats)", "value": opt(lr, "f_per_game")},
                {"quantity": "early-stop rule", "value": opt(lr, "rule")},
                {"quantity": "restart check passed", "value": opt(lr, "restart", "ok")},
                {"quantity": "training games", "value": opt(lr, "games")}]
        rep.add("### LR3 tuned on the pilot's games", "")
        rep.table(Table("pilot_lr3", (Col("quantity", "Quantity"), Col("value", "Value (10 significant digits)", auto)), rows,
                        rec.source("pilot", "lr3")))
        rep.table(Table("pilot_lr3_steps", STEP_COLS, step_rows(lr.get("steps") or [], "LR3"), rec.source("pilot", "lr3.steps")), show=False)
        for f in lr.get("flags") or []:
            rep.add(f"- Flag: {f}.")
        rep.add("")
    rep.part("the pilot's LR3 tuning", lr3)

    def selections():
        ev = p.get("evaluate") or {}
        rows = [{"family": "LR3", "selected": opt(p, "lr3", "key"), "configurations": opt(p, "lr3", "configurations", "LR3"),
                 "start": "counting solution", "validation": opt(ev, "validation_log_loss", "LR3")}]
        for fam, stage, start in (("M5.1", "m51_select", "M5.1_start"), ("M5.2", "hc_path", None), ("M5.2F", "hf", "M5.2F_start")):
            rows.append({"family": fam, "selected": opt(p, stage, "selected"), "configurations": opt(p, stage, "configurations"),
                         "start": opt(ev, "selected", start) if start else "path from LR3", "validation": opt(ev, "validation_log_loss", fam)})
        rep.add("### Selections", "")
        rep.table(Table("pilot_selections", (Col("family", "Family"), Col("selected", "Selected configuration"),
                                             Col("configurations", "Configurations tried", count), Col("start", "Start of the selected fit"),
                                             Col("validation", "Validation log loss (nats)", fixed(6))), rows,
                        "pilot record, keys `lr3`, `m51_select`, `hc_path`, `hf` and `evaluate.validation_log_loss`"))
    rep.part("the pilot's selections", selections)

    def comparisons():
        paired = rec.need("pilot", "evaluate", "paired")
        eps = rec.need("pilot", "evaluate", "epsilon")
        rep.add("### Paired comparisons on validation", "", f"ε = {eps * 1e3:g} × 10⁻³ nats. These are validation readouts of models tuned "
                "on the same games.", "")
        rep.table(paired_table("pilot_paired", paired, eps, rec.source("pilot", "evaluate.paired"), lambda k: "calibrated" not in k))
        rep.add("### H1.3 and H1.8 at 500k, as validation readouts", "", "Exploratory: each model was tuned on these validation games, "
                "and the verdicts belong to stage 1.5's single test look.", "")
        rep.table(readout_table("pilot_readouts", rec.need("pilot", "evaluate", "readouts"), rec.source("pilot", "evaluate.readouts")))
    rep.part("the pilot's comparisons and readouts", comparisons)


def section_tuning(rep: Report, rec: Records) -> None:
    def rank_curve():
        rows = []
        for scope, getter in (("full", lambda: rec.need("m51_sweep", "curve")), ("pilot", lambda: rec.need("pilot", "m51_sweep", "curve"))):
            try:
                curve = getter()
            except Missing:
                continue
            rows += [{"scope": scope, "k": opt(c, "k"), "mode": opt(c, "mode"), "validation": opt(c, "validation"),
                      "f_per_game": opt(c, "f_per_game"), "key": opt(c, "key")} for c in curve]
        if not rows:
            raise Missing("neither the m51_sweep record nor the pilot record has `curve`")
        above_best(rows, lambda r: r["scope"])
        rep.add("### M5.1 rank curve", "", "Each fit is at κ_F = 8 and κ_S = 1 from the spectral start. Mode early means D-064's early "
                "stop; tight fits ran to the tight stop.", "")
        t = rep.table(Table("rank_curve", (Col("scope", "Scope"), Col("k", "k", count), Col("mode", "Mode"),
                                           Col("validation", "Validation log loss (nats)", fixed(8)),
                                           Col("above_best", "Above the scope's best (10⁻³ nats)", fixed(4, 1e3)),
                                           Col("f_per_game", "F per game (nats)", fixed(8))), rows,
                          f"{rec.source('m51_sweep', 'curve')}; {rec.source('pilot', 'm51_sweep.curve')}"))
        rep.figure("rank_curve", "M5.1 validation log loss against k, full scale and 500k pilot", t, draw_rank_curve)
    rep.part("the M5.1 rank curve", rank_curve)

    def probes():
        rows = []
        for fam, path in (("M5.1", ("m51_sweep", "probe")), ("M5.2", ("hc_path", "probe")), ("M5.2F", ("hf", "probe"))):
            for scope, src in (("full", lambda: rec.need(*path)), ("pilot", lambda: rec.need("pilot", *path))):
                try:
                    pr = src()
                except Missing:
                    continue
                rows.append({"scope": scope, "family": fam, **{k: opt(pr, k) for k in ("config", "triggered", "f_gap_per_game", "validation_gap",
                                                                                     "passed", "adopted_rule", "margin")}})
        if not rows:
            raise Missing("no record has a `probe`")
        rep.add("### D-123's early-stop probes", "", "Each family's first tuning fit runs tight and records where OD-18's early stop "
                "would have triggered. The rule applies to the family's other tuning fits only if the probe passes.", "")
        rep.table(Table("early_stop_probes", (Col("scope", "Scope"), Col("family", "Family"), Col("config", "Probe configuration"),
                                              Col("triggered", "Rule triggered"), Col("f_gap_per_game", "F gap per game (nats)", sci()),
                                              Col("validation_gap", "Validation gap (nats)", sci()), Col("passed", "Passed"),
                                              Col("adopted_rule", "Adopted rule", sci(0)), Col("margin", "Decision margin (nats)", sci(1))),
                        rows, "the m51_sweep, hc_path and hf records and the pilot record, key `probe`"))
    rep.part("the early-stop probes", probes)

    def steps():
        rows = []
        for fam, stage in (("M5.1", "m51_select"), ("M5.2", "hc_path"), ("M5.2F", "hf")):
            if stage in rec.stages:
                rows += step_rows(rec.need(stage, "steps"), fam)
        if not rows:
            raise Missing("none of the m51_select, hc_path and hf records exists")
        rep.add("### Selection steps at full scale", "", "κ steps follow §7.3 as amended by D-117. Choices within the decision margin "
                "were taken on tight fits (D-064); a refinement is adopted at a gain of at least its threshold.", "")
        rep.table(Table("selection_steps", STEP_COLS, rows, "the m51_select, hc_path and hf records, key `steps`"))
    rep.part("the selection steps", steps)

    def regularization():
        rows = []
        for stage, key in (("m51_select", "fits"), ("hc_path", "path"), ("hf", "fits")):
            if stage in rec.stages:
                rows += fit_rows(rec.need(stage, key), "full")
        if not rows:
            raise Missing("none of the m51_select, hc_path and hf records exists")
        above_best(rows, lambda r: r["family"])
        t = rep.table(Table("regularization", (Col("family", "Family"), Col("config", "Configuration"), Col("mode", "Mode"),
                                               Col("validation", "Validation log loss (nats)", fixed(8)),
                                               Col("above_best", "Above the family's best (10⁻³ nats)", fixed(4, 1e3)),
                                               Col("passes", "Passes", count), Col("device", "Device")), rows,
                              "the m51_select record (`fits`), the hc_path record (`path`) and the hf record (`fits`)"), show=False)
        rep.add("### Penalty multipliers", "", "Every tuning fit's validation loss by configuration is in the table behind the figure. "
                "In a key, F, S, R and T are exponents of 2 for κ_F, κ_S, κ_R and κ_τ.", "")
        rep.figure("regularization", "Validation loss against κ_F at each tuned k (M5.1), κ_τ per κ_R (M5.2) and κ_R (M5.2F)", t,
                   draw_regularization)
    rep.part("the penalty multipliers", regularization)

    def parsimony():
        s = [x for x in rec.need("m51_select", "steps") if "by_k" in x]
        if not s:
            raise Missing("the m51_select record has no parsimony step")
        s = s[-1]
        best = s.get("best_validation")
        rows = [{"k": int(k), "config": c, "validation": v, "within": (v - best < s["threshold"]) if isinstance(best, (int, float)) else ABSENT,
                 "chosen": c == s.get("chosen")} for k, (c, v) in s["by_k"].items()]
        rep.add("### Parsimony (§3.6)", "", f"The rule takes the smallest k whose best fit is within {s['threshold'] * 1e3:g} × 10⁻³ nats of the "
                f"best. Chosen: {s.get('chosen')}; the refined best was {s.get('refined')}.", "")
        rep.table(Table("parsimony", (Col("k", "k", count), Col("config", "Best configuration at k"),
                                      Col("validation", "Validation log loss (nats)", fixed(10)), Col("within", "Within the threshold"),
                                      Col("chosen", "Chosen")), rows, rec.source("m51_select", "steps (parsimony)")))
    rep.part("the parsimony rule", parsimony)

    def hc():
        h = rec.need("hc_path")
        rep.add("### M5.2 (H-C) path", "", f"Selected {get(h, 'selected', what='the hc_path record')} after {opt(h, 'configurations')} "
                f"configurations, with the {opt(h, 'mu_rule')} residual-penalty rule.", "")
        lim = h.get("limit")
        if isinstance(lim, dict):
            rep.add(f"At τ above every singular value H-C reproduces LR3: relative F difference {sci()(lim.get('relative', ABSENT))}.", "")
    rep.part("the M5.2 path", hc)

    def hf():
        h = rec.need("hf")
        rep.add("### M5.2F", "", f"Selected {get(h, 'selected', what='the hf record')} after {opt(h, 'configurations')} configurations, "
                "at M5.1's selected k, κ_F and κ_S.", "")
        nest = h.get("nesting")
        if isinstance(nest, dict):
            for c in nest.get("checks") or []:
                rep.add(f"- {c.get('check')}: {sci()(c.get('value', ABSENT))} (expected {c.get('expected')}; ok {_text(bool(c.get('ok')))}).")
            rep.add("")
    rep.part("M5.2F's selection", hf)

    def ranks():
        cols = {"M5.1": opt(rec.stages.get("m51_seeds"), "selected_fit", "ranks"), "M5.2": opt(rec.stages.get("hc_path"), "final", "ranks"),
                "M5.2F": opt(rec.stages.get("hf"), "selected_fit", "ranks")}
        if all(v is ABSENT for v in cols.values()):
            raise Missing("no selected fit carries `ranks`")
        rows = [{"group": group_name(g), **{m: (v[g] if isinstance(v, list) and g < len(v) else ABSENT) for m, v in cols.items()}}
                for g in range(len(GROUPS))]
        rep.add("### Fitted ranks of the selected fits", "")
        rep.table(Table("fitted_ranks", (Col("group", "Group"), Col("M5.1", "M5.1", count), Col("M5.2", "M5.2 (H-C)", count),
                                         Col("M5.2F", "M5.2F", count)), rows,
                        "m51_seeds record `selected_fit.ranks`, hc_path record `final.ranks`, hf record `selected_fit.ranks`"))
    rep.part("the fitted ranks", ranks)

    flags = []
    for stage in ("m51_select", "hc_path", "hf"):
        flags += (rec.stages.get(stage) or {}).get("flags") or []
    if flags:
        rep.add("### Flags", "")
        rep.add(*[f"- {f}." for f in dict.fromkeys(flags)], "")


def section_seeds(rep: Report, rec: Records) -> None:
    def seeds(fam: str, stage: str, path: tuple):
        sd = rec.need(stage, *path)
        runs = get(sd, "runs", what=f"the {stage} record's seeds")
        rows = [{"family": fam, "start": k, "chosen": k == sd.get("chosen"), "f_per_game": opt(r, "f_per_game"),
                 "validation": opt(r, "validation"), "iterations": opt(r, "iterations"), "passes": opt(r, "passes"),
                 "seconds": opt(r, "seconds"), "restart_validation_change": opt(r, "restart", "validation_change"),
                 "table_max_difference": opt(sd, "table_max_difference", k)} for k, r in runs.items()]
        rep.add(f"### {fam} at {opt(sd, 'config')}", "", f"Spread of F per game {sci()(opt(sd, 'f_spread_per_game'))} nats; spread of "
                f"validation log loss {sci()(opt(sd, 'validation_spread'))} nats; negligible by §4.8's rule: {text(opt(sd, 'negligible'))}. "
                f"The selected start ({opt(sd, 'chosen')}) has the lowest training objective, never the best validation loss.", "")
        rep.table(Table(f"seeds_{fam.replace('.', '')}", (Col("start", "Start"), Col("chosen", "Selected"),
                                                         Col("f_per_game", "F per game (nats)", fixed(12)),
                                                         Col("validation", "Validation log loss (nats)", fixed(10)),
                                                         Col("passes", "Passes", count), Col("seconds", "Seconds", fixed(1)),
                                                         Col("restart_validation_change", "Restart: validation change (nats)", sci()),
                                                         Col("table_max_difference", "Max table difference from the selected", sci())),
                        rows, rec.source(stage, ".".join(path) or "runs")))
    rep.part("M5.1's seed protocol", lambda: seeds("M5.1", "m51_seeds", ()))

    def hm6():
        h = rec.need("m51_seeds", "hm6")
        rep.add(f"**HM6 (exploratory).** The spectral start and three random starts spread by {sci()(opt(h, 'validation_spread'))} nats "
                f"of validation log loss. Verdict by §8.3's rule (within 10⁻⁶ supports, above 10⁻⁵ refutes): {opt(h, 'verdict')}.", "")
    rep.part("HM6", hm6)
    rep.part("M5.2F's seed protocol", lambda: seeds("M5.2F", "hf", ("seeds",)))

    def checks():
        rows = []
        for fam, stage in (("M5.1", "m51_seeds"), ("M5.2", "hc_path"), ("M5.2F", "hf")):
            found = opt(rec.stages.get(stage), "verify", "checks")
            for c in found if isinstance(found, list) else []:
                rows.append({"family": fam, "check": opt(c, "check"), "value": opt(c, "value"), "expected": opt(c, "expected"), "ok": opt(c, "ok")})
        if not rows:
            raise Missing("no record has `verify.checks`")
        rep.add("### Checks of the selected fits", "", "Pass cap, restart check, D-119's certificate and, for GPU fits, the CPU rescoring.", "")
        rep.table(Table("final_fit_checks", (Col("family", "Family"), Col("check", "Check"), Col("value", "Value", check_value),
                                             Col("expected", "Expected"), Col("ok", "OK")), rows,
                        "the m51_seeds, hc_path and hf records, key `verify.checks`"))
    rep.part("the checks of the selected fits", checks)


def section_residual(rep: Report, rec: Records) -> None:
    r = rec.need("residual_diagnostic")
    rule = get(r, "rule", what="the residual_diagnostic record")
    rep.add(f"D-111 compares the linear one-step prediction of the cross-fitted residual penalty with the exact one. The largest "
            f"relative change of μ^EB over the 25 groups is {fixed(4)(opt(r, 'max_mu_change'))} against the threshold "
            f"{fixed(2)(opt(r, 'rule_threshold'))}, so the {rule} prediction is adopted. M5.1 configuration of the half-fold fits: "
            f"{opt(r, 'config')}.", "")
    h = opt(r, "hm7")
    rep.add(f"**HM7 (exploratory).** The median over groups of the adopted share 1 − τ²_R/τ² is {fixed(4)(opt(h, 'median_share'))}. "
            f"Supported within {opt(h, 'support')}, refuted {opt(h, 'refute')}. Verdict: {opt(h, 'verdict')}.", "")
    lin, ex = opt(r, "linear", "mu_eb"), opt(r, "exact", "mu_eb")

    def at(v, g):
        return v[g] if isinstance(v, list) and g < len(v) else ABSENT
    rows = [{"group": group_name(g), "mu_in": at(opt(r, "linear", "mu_in"), g), "mu_linear": at(lin, g), "mu_exact": at(ex, g),
             "mu_change": at(opt(r, "mu_change"), g),
             "mu_eb": at(opt(r, "mu_eb"), g), "share": at(opt(r, "share"), g)} for g in range(len(GROUPS))]
    rep.table(Table("residual_penalty", (Col("group", "Group"), Col("mu_in", "μ, in-sample (linear)", sig(6)),
                                         Col("mu_linear", "μ^EB, linear", sig(6)), Col("mu_exact", "μ^EB, exact", sig(6)),
                                         Col("mu_change", "Relative change", fixed(4)), Col("mu_eb", "μ^EB adopted", sig(6)),
                                         Col("share", "Share 1 − τ²_R/τ²", fixed(4))), rows,
                    rec.source("residual_diagnostic", "linear.mu_in, linear, exact, mu_change, mu_eb, share")))


def section_comparison(rep: Report, rec: Records) -> None:
    models = rec.need("evaluate", "models")
    rows = []
    for name, m in models.items():
        if name == "baseline":
            rows.append({"model": name, "log_loss": opt(m, "validation_log_loss"), "delta": BLANK, "accuracy": BLANK, "auc": BLANK,
                         "brier": BLANK, "slope": BLANK, "intercept": BLANK, **{f"f_{t}": BLANK for t in TAILS}})
            continue
        rows.append({"model": name, "log_loss": opt(m, "validation_log_loss"), "delta": opt(m, "delta"), "accuracy": opt(m, "accuracy"),
                     "auc": opt(m, "auc"), "brier": opt(m, "brier"), "slope": opt(m, "calibration", "slope"),
                     "intercept": opt(m, "calibration", "intercept"), **{f"f_{t}": opt(m, "spread", "f_t", t) for t in TAILS}})
    rep.add("Δ is the model's gain over the side-and-server baseline, in 10⁻³ nats per game with its 95% interval. F_t is the share of "
            "validation games whose favourite has probability at least t. Calibration slope and intercept carry 95% intervals. The "
            "evaluation records only the baseline's log loss.", "")
    t = rep.table(Table("model_comparison", (Col("model", "Model"), Col("log_loss", "Log loss (nats)", fixed(6)),
                                             Col("delta", "Δ (10⁻³ nats) [95% CI]", interval(3)), Col("accuracy", "Accuracy", fixed(4)),
                                             Col("auc", "AUC", fixed(4)), Col("brier", "Brier", fixed(5)),
                                             Col("slope", "Slope [95% CI]", interval(3, 1.0)), Col("intercept", "Intercept [95% CI]", interval(3, 1.0)),
                                             *[Col(f"f_{t}", f"F_{float(t):.2f}", fixed(3)) for t in TAILS]), rows,
                        rec.source("evaluate", "models")))
    rep.figure("model_comparison", "Gain over the baseline per model with 95% intervals", t,
               draw_intervals("model", "delta", "Gain over the side-and-server baseline", "Δ validation log loss (10⁻³ nats), 95% CI"))

    def calibration():
        rows = []
        for m in FITTED:
            for i, b in enumerate(get(models, m, "reliability", what="the evaluate record's models")):
                w = b.get("wilson") or [None, None]
                rows.append({"model": m, "bin": i, "games": opt(b, "games"), "mean_q": opt(b, "mean_q"), "win_rate": opt(b, "win_rate"),
                             "wilson_low": w[0], "wilson_high": w[1]})
        t = rep.table(Table("calibration", (Col("model", "Model"), Col("bin", "Bin", count), Col("games", "Games", count),
                                            Col("mean_q", "Mean q", fixed(4)), Col("win_rate", "Win rate", fixed(4))), rows,
                            rec.source("evaluate", "models.*.reliability")), show=False)
        rep.figure("calibration", "Reliability curves of LR3, M5.1, M5.2 and M5.2F", t, lambda plt, r: draw_small_multiples(plt, r, "calibration"))
    rep.part("the reliability curves", calibration)

    def distribution():
        rows = []
        for m in FITTED:
            d = get(models, m, "distribution", what="the evaluate record's models")
            edges, counts = d["histogram_edges"], d["histogram"]
            rows += [{"model": m, "from": edges[i], "to": edges[i + 1], "games": c} for i, c in enumerate(counts)]
        t = rep.table(Table("probability_distribution", (Col("model", "Model"), Col("from", "From", fixed(2)), Col("to", "To", fixed(2)),
                                                         Col("games", "Games", count)), rows,
                            rec.source("evaluate", "models.*.distribution")), show=False)
        q = [{"model": m, **{f"q{k}": v for k, v in get(models, m, "distribution", "quantiles", what="the evaluate record's models").items()}}
             for m in FITTED]
        rep.table(Table("probability_quantiles", (Col("model", "Model"), *[Col(f"q{k}", f"{float(k):.0%} quantile", fixed(4))
                                                                          for k in ("0.05", "0.25", "0.5", "0.75", "0.95")]), q,
                        rec.source("evaluate", "models.*.distribution.quantiles")))
        rep.figure("probability_distribution", "Histograms of the predicted blue win probability", t,
                   lambda plt, r: draw_small_multiples(plt, r, "histogram"))
    rep.part("the predicted-probability distributions", distribution)


def section_paired(rep: Report, rec: Records) -> None:
    paired = rec.need("evaluate", "paired")
    eps = rec.need("evaluate", "epsilon")
    rep.add(f"Every comparison is paired game by game on the validation fold. ε = {eps * 1e3:g} × 10⁻³ nats, the smallest effect worth "
            "caring about (§8.2).", "")
    t = rep.table(paired_table("paired", paired, eps, rec.source("evaluate", "paired"), lambda k: "calibrated" not in k))
    rep.figure("paired", "Paired differences with 95% intervals and the ±ε band", t,
               draw_intervals("comparison", "estimate", "Paired validation differences (dashed: ±ε)",
                              "B − A validation log loss (10⁻³ nats), 95% CI", ((eps, "+ε"), (-eps, "-ε"))))


def section_calibrated(rep: Report, rec: Records) -> None:
    paired = rec.need("evaluate", "paired")
    eps = rec.need("evaluate", "epsilon")
    rep.add("Each fitted family's draft part is scaled by a slope fitted on the other half of the validation games, the same procedure "
            "for every family, so the comparisons are fair. The in-sample slope is an optimistic diagnostic.", "")
    rep.table(paired_table("paired_calibrated", paired, eps, rec.source("evaluate", "paired"), lambda k: "calibrated" in k))

    def slopes():
        s = rec.need("evaluate", "calibration_slopes")
        models = rec.need("evaluate", "models")
        rows = []
        for m, v in s.items():
            sl = opt(models, m, "calibration", "slope")
            miss = (sl["low"] > 1 + CALIBRATION_MISS or sl["high"] < 1 - CALIBRATION_MISS) if est_ok(sl) else ABSENT
            rows.append({"model": m, "fitted_on_A": opt(v, "fitted_on_A"), "fitted_on_B": opt(v, "fitted_on_B"),
                         "in_sample": opt(v, "in_sample"), "slope": sl, "misses": miss})
        rep.table(Table("calibration_slopes", (Col("model", "Model"), Col("fitted_on_A", "Slope fitted on half A", fixed(4)),
                                               Col("fitted_on_B", "Slope fitted on half B", fixed(4)), Col("in_sample", "In-sample slope", fixed(4)),
                                               Col("slope", "Calibration slope [95% CI]", interval(3, 1.0)),
                                               Col("misses", "Interval misses 1 by more than 0.02 (§7.5)")), rows,
                        f"{rec.source('evaluate', 'calibration_slopes')}; models.*.calibration.slope"))
    rep.part("the calibration slopes", slopes)


def section_strata(rep: Report, rec: Records) -> None:
    st = rec.need("evaluate", "strata")
    rep.add("Strata come from training counts only and read no outcome. Intervals are Bonferroni-corrected across each definition's bins.", "")
    edges = opt(st, "median_quartile_edges")
    for name, title in (("median_pair_count_quartile", "Quartile of the median training count over a game's 45 pair cells"),
                        ("top_lane_count", "Training count of the game's top-lane cell")):
        def one(name=name, title=title):
            d = get(st, "definitions", name, what="the evaluate record's strata")
            rows = [{"bin": opt(b, "bin"), "games": opt(b, "games"), **{p: opt(b, p) for p in MAIN_PAIRS}} for b in d["bins"]]
            extra = f" Quartile edges: {', '.join(f'{e:g}' for e in edges)} games." if isinstance(edges, list) and name.startswith("median") else ""
            rep.add(f"### {title}", "", f"Simultaneous z = {fixed(3)(opt(d, 'bonferroni_z'))}.{extra}", "")
            rep.table(Table(f"strata_{name}", (Col("bin", "Bin"), Col("games", "Validation games", count),
                                               *[Col(p, f"{p} (10⁻³ nats) [CI]", interval(3)) for p in MAIN_PAIRS]), rows,
                            rec.source("evaluate", f"strata.definitions.{name}")))
        rep.part(f"the strata by {name}", one)

    def hm5():
        h = get(st, "hm5", what="the evaluate record's strata")
        diffs = {k: v for k, v in h.items() if isinstance(v, dict)}
        rep.add("### HM5 (exploratory)", "", f"Rule: {text(opt(h, 'rule'))}. Verdict: {text(opt(h, 'verdict'))}.", "")
        if diffs:
            rep.table(Table("hm5", (Col("difference", "Difference between bins"), Col("estimate", "Estimate (10⁻³ nats) [95% CI]", interval(3))),
                            [{"difference": k, "estimate": v} for k, v in diffs.items()], rec.source("evaluate", "strata.hm5")))
        else:
            rep.add("The record holds no difference between bins.", "")
    rep.part("HM5", hm5)


def section_optimism(rep: Report, rec: Records) -> None:
    o = rec.need("evaluate", "optimism")
    rep.add("Each family's configuration is selected on one half of the validation games and scored on the other (§3.6 item 4). The cost "
            "is the out-of-half loss of the half's choice minus that of the whole-fold choice; optimism is how much better the choice "
            "looks in its own half than out of it, relative to the whole-fold choice.", "")
    rows = [{"family": f, "configurations": opt(v, "configurations"), "all": opt(v, "selected", "all"), "A": opt(v, "selected", "A"),
             "B": opt(v, "selected", "B"), "agree": opt(v, "agree"), "cost_A": opt(v, "cost_of_half_selection", "A"),
             "cost_B": opt(v, "cost_of_half_selection", "B"), "optimism_mean": opt(v, "optimism_mean")} for f, v in o.items()]
    if not rows:
        raise Missing("the evaluate record's `optimism` is empty: no family touched two configurations")
    rep.table(Table("optimism", (Col("family", "Family"), Col("configurations", "Configurations", count), Col("all", "Selected on all"),
                                 Col("A", "Selected on half A"), Col("B", "Selected on half B"), Col("agree", "Agree"),
                                 Col("cost_A", "Cost, half A (10⁻³ nats)", fixed(4, 1e3)), Col("cost_B", "Cost, half B (10⁻³ nats)", fixed(4, 1e3)),
                                 Col("optimism_mean", "Mean optimism (10⁻³ nats)", fixed(4, 1e3))), rows, rec.source("evaluate", "optimism")))


def section_readouts(rep: Report, rec: Records) -> None:
    rep.add("Every readout and verdict below is exploratory. The models were tuned on these validation games, and the hypotheses' "
            "verdicts come from stage 1.5's single test look (§7.8). HM1 to HM3 were judged at checkpoint B and are not in these records.", "")
    rep.part("the readouts of H1.3, H1.8 and H1.9", lambda: rep.table(readout_table("readouts", rec.need("evaluate", "readouts"),
                                                                                    rec.source("evaluate", "readouts"))))

    def forecasts():
        f = rec.need("evaluate", "forecasts")
        rows = []
        for name in ("HM4", "HM5", "HM6", "HM7"):
            v = opt(f, name)
            stat = ABSENT
            if name == "HM4":
                stat = interval(3)(opt(v, "estimate")) + " × 10⁻³ nats"
            elif name == "HM5":
                diffs = {k: e for k, e in v.items() if isinstance(e, dict)} if isinstance(v, dict) else {}
                stat = "; ".join(f"{k}: {interval(3)(e)} × 10⁻³ nats" for k, e in diffs.items()) or "no difference recorded" 
            elif name == "HM6":
                stat = f"spread {sci()(opt(v, 'validation_spread'))} nats"
            elif name == "HM7":
                stat = f"median share {fixed(4)(opt(v, 'median_share'))}"
            rows.append({"forecast": name, "statistic": stat, "verdict": opt(v, "verdict"), "status": "exploratory"})
        rep.table(Table("forecasts", (Col("forecast", "Stage forecast"), Col("statistic", "Statistic"), Col("verdict", "Verdict"),
                                      Col("status", "Status")), rows, rec.source("evaluate", "forecasts")))
    rep.part("the stage forecasts HM4 to HM7", forecasts)


def section_training(rep: Report, rec: Records) -> None:
    tr = rec.need("evaluate", "training_log_loss")
    va = rec.need("evaluate", "validation_log_loss")
    rows = []
    for m in tr:
        t, v = tr[m], opt(va, m)
        rows.append({"model": m, "training": t, "validation": v,
                     "gap": v - t if isinstance(v, (int, float)) and isinstance(t, (int, float)) else ABSENT})
    rep.add("Training log loss is the unpenalized mean over the scope's training games.", "")
    rep.table(Table("training_validation", (Col("model", "Model"), Col("training", "Training log loss (nats)", fixed(6)),
                                            Col("validation", "Validation log loss (nats)", fixed(6)),
                                            Col("gap", "Validation − training (10⁻³ nats)", fixed(3, 1e3))), rows,
                    rec.source("evaluate", "training_log_loss, validation_log_loss")))


def section_parameters(rep: Report, rec: Records) -> None:
    p = rec.need("evaluate", "parameters")
    rows = []
    for m, v in p.items():
        r = v.get("ranks")
        rows.append({"model": m, "parameters": opt(v, "parameters"), "approximate_free": opt(v, "approximate_free"), "k": opt(v, "k"),
                     "max_rank": max(r) if isinstance(r, list) and r else ABSENT, "rank_sum": sum(r) if isinstance(r, list) else ABSENT,
                     "ranks": opt(v, "ranks")})
    rep.add("Parameters count every stored coefficient. The approximate free count uses the fitted ranks (§4.6).", "")
    rep.table(Table("parameters", (Col("model", "Model"), Col("parameters", "Parameters", count), Col("approximate_free", "Approximate free", count),
                                   Col("k", "k", count), Col("max_rank", "Largest fitted rank", count),
                                   Col("rank_sum", "Sum of fitted ranks over 25 groups", count)), rows, rec.source("evaluate", "parameters")))


def section_compute(rep: Report, rec: Records) -> None:
    def per_family():
        c = rec.need("evaluate", "compute")
        rows = [{"family": FAMILY.get(f, f), "fits": opt(v, "fits"), "passes": opt(v, "passes"), "seconds": opt(v, "seconds"),
                 "devices": opt(v, "devices")} for f, v in c.items()]
        rep.add("### Fits the evaluation replay touched", "")
        rep.table(Table("compute_families", (Col("family", "Family"), Col("fits", "Fits", count), Col("passes", "Passes", count),
                                             Col("seconds", "Optimizer seconds", fixed(1)), Col("devices", "Devices")), rows,
                        rec.source("evaluate", "compute")))
    rep.part("the evaluation's compute summary", per_family)

    def runtime():
        fits = stage_fits(rec)
        if not fits:
            raise Missing("no stage record holds a fit summary")
        agg = {}
        for f in fits:
            scale = "pilot" if str(f["scope"]).startswith("pilot") else "full scale"
            a = agg.setdefault((f["family"], f["device"], scale), {"family": f["family"], "device": f["device"], "scale": scale,
                                                                   "fits": 0, "passes": 0.0, "seconds": 0.0})
            a["fits"] += 1
            a["passes"] += float(f["passes"] or 0)
            a["seconds"] += float(f["seconds"] or 0)
        rows = sorted(agg.values(), key=lambda r: (r["scale"] != "full scale", r["family"], str(r["device"])))
        rep.add("### Fits by family, device and scale", "", "Sums over the distinct fit summaries in the stage records, one per scope "
                "and key; half-fold fits count with their scale.", "")
        t = rep.table(Table("runtime", (Col("family", "Family"), Col("device", "Device"), Col("scale", "Scale"), Col("fits", "Fits", count),
                                        Col("passes", "Passes", count), Col("seconds", "Optimizer seconds", fixed(1))), rows,
                            "the fit summaries of every stage record"))
        rep.table(Table("fits", (Col("scope", "Scope"), Col("family", "Family"), Col("key", "Key"), Col("device", "Device"),
                                 Col("passes", "Passes", count), Col("seconds", "Seconds", fixed(2))), fits,
                        "the fit summaries of every stage record"), show=False)
        rep.figure("runtime", "Optimizer seconds per family, device and scale", t, draw_runtime)
    rep.part("the runtime by family and device", runtime)

    def memory():
        rows = [{"record": n, "seconds": opt(r, "run", "seconds"), "seconds_with_load": opt(r, "run", "seconds_with_load"),
                 "peak_private_mb": opt(r, "run", "memory", "peak_private_mb"), "peak_working_set_mb": opt(r, "run", "memory", "peak_working_set_mb"),
                 "watchdog_private_ws_mb": opt(r, "run", "watchdog", "peak", "private_working_set_mb"),
                 "gpu_dedicated_mb": opt(r, "run", "watchdog", "peak", "gpu_dedicated_mb"),
                 "lowest_available_mb": opt(r, "run", "watchdog", "lowest_available_mb")} for n, r in rec.runs.items() if r]
        if not rows:
            raise Missing("no run record was found beside the stage folders")
        stage_rows = [{"stage": s, "record": rec.origin[s].name, "seconds": opt(r, "seconds")} for s, r in rec.stages.items()]
        rep.add("### Run time and peak memory per run record", "")
        rep.table(Table("memory", (Col("record", "Record name"), Col("seconds", "Run seconds", fixed(1)),
                                   Col("seconds_with_load", "With loading", fixed(1)), Col("peak_private_mb", "Peak private (MB)", count),
                                   Col("peak_working_set_mb", "Peak working set (MB)", count),
                                   Col("watchdog_private_ws_mb", "Sampled private working set (MB)", count),
                                   Col("gpu_dedicated_mb", "Sampled dedicated GPU (MB)", count),
                                   Col("lowest_available_mb", "Lowest available RAM (MB)", count)), rows,
                        "the run records, keys `run.seconds`, `run.memory` and `run.watchdog`"))
        rep.table(Table("stage_seconds", (Col("stage", "Stage"), Col("record", "Record name"), Col("seconds", "Seconds", fixed(1))),
                        stage_rows, "the stage records, key `seconds`"))
    rep.part("the run times and peak memory", memory)

    def convergence():
        rows = []
        for m, stage, key in (("M5.1", "m51_seeds", "selected_fit"), ("M5.2", "hc_path", "final"), ("M5.2F", "hf", "selected_fit")):
            if stage not in rec.stages:
                continue
            f = rec.need(stage, key)
            games, final = f.get("games"), f.get("f_per_game")
            for pt in f.get("trace") or []:
                gap = pt[2] / games - final if isinstance(games, (int, float)) and games and isinstance(final, (int, float)) else ABSENT
                rows.append({"model": m, "key": f.get("key"), "passes": pt[0], "seconds": pt[1], "f": pt[2], "grad_norm": pt[3], "gap": gap})
        if not rows:
            raise Missing("no selected fit carries a `trace`")
        t = rep.table(Table("convergence", (Col("model", "Model"), Col("passes", "Passes", count), Col("f", "F (nats)", fixed(6)),
                                            Col("gap", "F per game minus final (nats)", sci())), rows,
                            "the m51_seeds record `selected_fit.trace`, hc_path `final.trace`, hf `selected_fit.trace` "
                            "([passes, seconds, F, gradient norm]); F per game is F / `games`, the final is `f_per_game`"), show=False)
        rep.figure("convergence", "Training objective per game minus its final value against passes, selected fits", t, draw_convergence)
    rep.part("the convergence traces", convergence)


def section_m53(rep: Report, rec: Records) -> None:
    m = rec.need("m53")
    rep.add(f"M5.3 compares five residual definitions in one gauge at k = {opt(m, 'k')}: R-svd (LR3 minus its rank-k SVD), R-w (LR3 "
            "minus its weighted rank-k approximation), R-diff (LR3 minus M5.1's L), R-HC and R-HF (the hybrids' R). Magnitudes differ "
            "by construction, so agreement uses z = R / SE, ranks and signs.", "")
    limits = m.get("limits")
    if limits:
        rep.add(f"**Limits.** {limits}", "")
    thresholds = list(get(m, "by_min_games", what="the m53 record"))

    def agreement():
        rows = []
        for mg in thresholds:
            for pair, v in get(m, "by_min_games", mg, "agreement", what="the m53 record").items():
                rows.append({"min_games": mg, "pair": f"{v.get('a')} vs {v.get('b')}", "a": opt(v, "a"), "b": opt(v, "b"),
                             "median_corr_z": opt(v, "median_corr_z"),
                             "median_spearman": opt(v, "median_spearman"), "median_jaccard_z": opt(v, "median_jaccard_z"),
                             "cells": sum(g.get("cells") or 0 for g in v.get("groups") or [])})
        rep.add("### Agreement between definitions", "", "Medians over the 25 groups of the game-weighted correlation of z, the Spearman "
                "correlation of R, and the Jaccard overlap of the top 50 cells by |z|, over cells with at least the stated games.", "")
        t = rep.table(Table("residual_agreement", (Col("min_games", "Min games"), Col("pair", "Definitions"),
                                                   Col("cells", "Qualifying cells", count), Col("median_corr_z", "Median z correlation", fixed(3)),
                                                   Col("median_spearman", "Median Spearman", fixed(3)), Col("median_jaccard_z", "Median Jaccard", fixed(3))),
                              rows, rec.source("m53", "by_min_games.*.agreement")))
        rep.figure("residual_agreement", "Median z correlation between residual definitions", t, draw_agreement)
    rep.part("the agreement between definitions", agreement)

    def examples():
        mg = "1000" if "1000" in thresholds else thresholds[0]
        ex = get(m, "by_min_games", mg, "examples", what="the m53 record")
        if not ex:
            raise Missing(f"the m53 record's `by_min_games.{mg}.examples` is empty: no named champion pair is in this data")
        rows = [{"label": opt(e, "label"), "group": group_name(e["g"]) if isinstance(e.get("g"), int) else ABSENT, "games": opt(e, "games"),
                 "qualifies": opt(e, "qualifies"), "flipped": opt(e, "flipped"), **{d: opt(e, "defs", d) for d in DEFINITIONS}} for e in ex]

        def zcell(d):
            if not isinstance(d, dict):
                return text(d)
            halves = "" if "half_a_same_sign" not in d else (f" (A {'same' if d['half_a_same_sign'] else 'opposite'}, "
                                                            f"B {'same' if d.get('half_b_same_sign') else 'opposite'})")
            return f"{fixed(2)(d.get('z', ABSENT))}{halves}"
        rep.add("### Named examples", "", f"z of each definition at the cell, with whether each half's value has the same sign as the "
                f"full value. Ranks and qualification use cells with at least {int(mg):,} games. A lane pair given in the other order is "
                "reported negated (flipped).", "")
        t = rep.table(Table("examples", (Col("label", "Example"), Col("group", "Group"), Col("games", "Training games", count),
                                         Col("qualifies", "Qualifies"), *[Col(d, f"{d} z (half signs)", _fmt(zcell)) for d in DEFINITIONS]),
                            rows, rec.source("m53", f"by_min_games.{mg}.examples")))
        rep.figure("examples", "z of each named example under each residual definition", t, draw_examples)
        ss = m.get("shared_specific") or {}
        if any(ss.values()):
            by_cell = {(e.get("g"), e.get("x"), e.get("y")): e.get("label") for e in ex}
            share_rows = []
            for d, lst in ss.items():
                for c in lst:
                    share_rows.append({"label": by_cell.get((c.get("g"), c.get("x"), c.get("y")), ABSENT), "definition": d,
                                       "L": opt(c, "L"), "R": opt(c, "R"), "beta": opt(c, "beta"), "share": opt(c, "share")})
            rep.add("Shared against specific (R2): L, R, β = L + R and the share |R| / (|L| + |R|) per example and definition.", "")
            rep.table(Table("shared_specific", (Col("label", "Example"), Col("definition", "Definition"), Col("L", "L", fixed(4)),
                                                Col("R", "R", fixed(4)), Col("beta", "β", fixed(4)), Col("share", "Share", fixed(3))),
                            share_rows, rec.source("m53", "shared_specific")))
    rep.part("the named examples", examples)

    def replication():
        rows = []
        for mg in thresholds:
            for d, v in get(m, "by_min_games", mg, "replication", what="the m53 record").items():
                p = v.get("pooled") or {}
                rows.append({"min_games": mg, "definition": d, "cells": opt(p, "cells"), "selected": opt(p, "selected"),
                             "slope_ab": opt(p, "a_to_b", "slope"), "slope_ba": opt(p, "b_to_a", "slope"), "slope": opt(p, "average", "slope"),
                             "sign_agreement": opt(p, "average", "sign_agreement"), "jaccard": opt(p, "jaccard")})
        rep.add("### Replication slopes (§6.3)", "", "The 50 largest |R| on one half regressed on the other half, pooled over groups. A "
                "slope below 1 measures the regression to the mean that shrinkage leaves.", "")
        rep.table(Table("replication", (Col("min_games", "Min games"), Col("definition", "Definition"), Col("cells", "Cells", count),
                                        Col("selected", "Selected", count), Col("slope_ab", "Slope A→B", fixed(3)), Col("slope_ba", "Slope B→A", fixed(3)),
                                        Col("slope", "Average slope", fixed(3)), Col("sign_agreement", "Sign agreement", fixed(3)),
                                        Col("jaccard", "Top-50 Jaccard", fixed(3))), rows, rec.source("m53", "by_min_games.*.replication.*.pooled")))
    rep.part("the replication slopes", replication)

    def extremes():
        mg = "1000" if "1000" in thresholds else thresholds[0]
        tc = get(m, "by_min_games", mg, "top_cells", what="the m53 record")
        rows = []
        for d, groups in tc.items():
            for g, sides in enumerate(groups):
                for side in ("positive", "negative"):
                    for c in sides.get(side) or []:
                        rows.append({"definition": d, "group": group_name(g), "side": side, "row": opt(c, "row"), "col": opt(c, "col"),
                                     "games": opt(c, "games"), "value": opt(c, "value"), "se": opt(c, "se"), "z": opt(c, "z")})
        rep.table(Table("top_cells", (Col("definition", "Definition"), Col("group", "Group"), Col("side", "Side"), Col("row", "Row"),
                                      Col("col", "Column"), Col("games", "Games", count), Col("value", "R", fixed(4)), Col("z", "z", fixed(2))),
                        rows, rec.source("m53", f"by_min_games.{mg}.top_cells")), show=False)
        disc = [{"group": group_name(c["g"]) if isinstance(c.get("g"), int) else ABSENT, "row": opt(c, "row"), "col": opt(c, "col"),
                 "games": opt(c, "games"), "strong": opt(c, "strong"), "strong_z": opt(c, "strong_z"), "opposite_sign": opt(c, "opposite_sign"),
                 "weak_elsewhere": opt(c, "weak_elsewhere"), **{f"z_{d}": opt(c, "z", d) for d in DEFINITIONS}}
                for c in get(m, "by_min_games", mg, "discordant", what="the m53 record")]
        rep.add("### Discordant and counterintuitive cells", "", f"Cells with at least {int(mg):,} games and |z| ≥ 3 under one definition "
                "and either the opposite sign under another or |z| < 1 under every other.", "")
        if disc:
            rep.table(Table("discordant", (Col("group", "Group"), Col("row", "Row"), Col("col", "Column"), Col("games", "Games", count),
                                           Col("strong", "Strong under"), Col("strong_z", "z", fixed(2)), Col("opposite_sign", "Opposite sign elsewhere"),
                                           Col("weak_elsewhere", "Weak elsewhere"), *[Col(f"z_{d}", f"{d} z", fixed(2)) for d in DEFINITIONS]),
                            disc, rec.source("m53", f"by_min_games.{mg}.discordant")))
        else:
            rep.add(f"The record lists no discordant cell at {int(mg):,} games.", "")
        dis = []
        for d, lst in (get(m, "by_min_games", mg, "disagreements", what="the m53 record")).items():
            dis += [{"definition": d, "group": group_name(c["g"]) if isinstance(c.get("g"), int) else ABSENT, "row": opt(c, "row"),
                     "col": opt(c, "col"), "games": opt(c, "games"), "L": opt(c, "L"), "R": opt(c, "R")} for c in lst]
        rep.add("Cells where the shared part L and the residual R are both nonzero with opposite signs (R9), the largest min(|L|, |R|) "
                "first, per definition.", "")
        if dis:
            rep.table(Table("disagreements", (Col("definition", "Definition"), Col("group", "Group"), Col("row", "Row"), Col("col", "Column"),
                                              Col("games", "Games", count), Col("L", "L", fixed(4)), Col("R", "R", fixed(4))), dis,
                            rec.source("m53", f"by_min_games.{mg}.disagreements")))
        else:
            rep.add(f"The record lists no such cell at {int(mg):,} games.", "")
    rep.part("the extreme, discordant and negative cells", extremes)

    def stability():
        rows = []
        for mg in thresholds:
            for pair, v in get(m, "by_min_games", mg, "stability", what="the m53 record").items():
                rows.append({"min_games": mg, "a": opt(v, "a"), "b": opt(v, "b"), "median_corr": opt(v, "median_corr"),
                             "median_jaccard": opt(v, "median_jaccard")})
        rep.add("### Stability across ranks, penalties, starts and halves (§5.7)", "", "Pairs involving the selected hybrids' residuals; "
                "the table behind it holds every pair of variants.", "")
        rep.table(Table("stability_all", (Col("min_games", "Min games"), Col("a", "Variant A"), Col("b", "Variant B"),
                                          Col("median_corr", "Median correlation", fixed(3)), Col("median_jaccard", "Median top-50 Jaccard", fixed(3))),
                        rows, rec.source("m53", "by_min_games.*.stability")), show=False)
        sel = [r for r in rows if str(r["a"]).startswith("selected")]
        rep.table(Table("stability", (Col("min_games", "Min games"), Col("a", "Variant A"), Col("b", "Variant B"),
                                      Col("median_corr", "Median correlation", fixed(3)), Col("median_jaccard", "Median top-50 Jaccard", fixed(3))),
                        sel, rec.source("m53", "by_min_games.*.stability (variant A selected)")))
        sub = get(m, "subspace", what="the m53 record")
        srows = [{"group": group_name(int(g)), "rank": opt(v, "M5.1 halves", "rank"), "halves": opt(v, "M5.1 halves", "mean"),
                  "m51_hf": opt(v, "M5.1 vs M5.2F", "mean")} for g, v in sub.items()]
        rep.add("Mean squared principal cosine between leading singular subspaces of L: M5.1's two half-fold fits, and M5.1 against M5.2F.", "")
        rep.table(Table("subspace", (Col("group", "Group"), Col("rank", "Rank", count), Col("halves", "M5.1 halves", fixed(3)),
                                     Col("m51_hf", "M5.1 vs M5.2F", fixed(3))), srows, rec.source("m53", "subspace")))
    rep.part("the stability of the residuals", stability)

    def distributions():
        dist = get(m, "distributions", what="the m53 record")
        rows = [{"group": group_name(g), **{d: (opt(dist, d, g, "sd_R")) for d in DEFINITIONS}} for g in range(len(GROUPS))]
        rep.add("### Residual distributions (R3) and the funnel (R5)", "", "Game-weighted standard deviation of R per group (log-odds).", "")
        rep.table(Table("residual_sd", (Col("group", "Group"), *[Col(d, d, sig(3)) for d in DEFINITIONS]), rows, rec.source("m53", "distributions.*.sd_R")))
        full = [{"definition": d, "group": group_name(g), **{k: opt(row, k) for k in ("cells", "games", "sd_R", "sd_L", "excess_kurtosis_R")}}
                for d, lst in dist.items() for g, row in enumerate(lst)]
        rep.table(Table("residual_distributions_by_group", (Col("definition", "Definition"), Col("group", "Group"), Col("sd_R", "SD of R", sig(3)),
                                                            Col("sd_L", "SD of L", sig(3)), Col("excess_kurtosis_R", "Excess kurtosis of R", fixed(2))),
                        full, rec.source("m53", "distributions")), show=False)
        fun = get(m, "funnel", what="the m53 record")
        frows = [{"definition": d, "lo": opt(b, "lo"), "hi": opt(b, "hi"), "cells": opt(b, "cells"), "median_abs": opt(b, "median_abs"),
                  "p90_abs": opt(b, "p90_abs")} for d, v in fun.items() for b in (v.get("pooled") or [])]
        t = rep.table(Table("residual_funnel", (Col("definition", "Definition"), Col("lo", "Games from", count), Col("hi", "to (exclusive)", upper_bound),
                                                Col("cells", "Cells", count), Col("median_abs", "Median |R|", sig(3)), Col("p90_abs", "90th percentile |R|", sig(3))),
                              frows, rec.source("m53", "funnel.*.pooled")))
        rep.figure("residual_distributions", "Median |residual| against games per cell for each definition", t, draw_funnel)
    rep.part("the residual distributions", distributions)


def section_efficiency(rep: Report, rec: Records) -> None:
    pilot = rec.need("pilot", "evaluate", "paired")
    full = rec.need("evaluate", "paired")
    rows = [{"comparison": p, "pilot": opt(pilot, p), "full": opt(full, p)} for p in MAIN_PAIRS]
    rep.add("The same three comparisons at 500k training games and at full scale, each family tuned at its size (§7.7). The pilot "
            "sets no full-scale value.", "")
    t = rep.table(Table("data_efficiency", (Col("comparison", "Comparison"), Col("pilot", "500k pilot (10⁻³ nats) [95% CI]", interval(3)),
                                            Col("full", "Full scale (10⁻³ nats) [95% CI]", interval(3))), rows,
                        f"{rec.source('pilot', 'evaluate.paired')}; {rec.source('evaluate', 'paired')}"))
    rep.figure("data_efficiency", "Gains at 500k games next to full-scale gains", t, draw_efficiency)


SECTIONS = (("Provenance", section_provenance), ("The 500k pilot", section_pilot), ("Full-scale tuning", section_tuning),
            ("Seeds and HM6", section_seeds), ("Residual penalty", section_residual), ("Model comparison", section_comparison),
            ("Paired comparisons", section_paired), ("Calibrated comparisons", section_calibrated),
            ("Support strata and HM5", section_strata), ("Selection optimism", section_optimism),
            ("Readouts and stage forecasts", section_readouts), ("Training versus validation loss", section_training),
            ("Parameter counts", section_parameters), ("Compute", section_compute), ("M5.3 residual analysis", section_m53),
            ("Data efficiency", section_efficiency))


def build(rec: Records, dest: Path, plt) -> Report:
    rep = Report(rec, dest, plt)
    rep.add("# Q1.4 M5 checkpoint D" + (": smoke run" if rec.smoke else ": results"), "")
    if rec.smoke:
        rep.add("> **Smoke run: nothing here is a result.** These records come from the synthetic smoke subsample. They test the "
                "code paths, records and gates, not the models.", "")
    rep.add("Generated by `python -m scripts.q1_4.m5_report` from the JSON records listed under Provenance. It reads no data and "
            "fits nothing. A missing record or key prints \"Not available\" or \"not available\"; \"n/a\" is a null in the record. "
            "\"A - B\" is B's mean validation log loss minus A's, positive when A is better, in 10⁻³ nats with the player-clustered "
            "95% interval. Results describe patches 16.19 to 16.23 and the sampled players.", "")
    for heading, fn in SECTIONS:
        rep.add(f"## {heading}", "")
        rep.part(heading.lower(), lambda fn=fn: fn(rep, rec))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    ap.add_argument("--smoke", action="store_true", help="render the smoke run's records (<out>/m5_smoke/d)")
    ap.add_argument("--names", help="comma-separated run names whose stage folders to search, default every folder")
    ap.add_argument("--dest", type=Path, help="output folder, default <out>/m5/d/report (m5_smoke with --smoke)")
    args = ap.parse_args(argv)
    root = stage_dir(args.out, args.smoke)
    names = tuple(n for n in args.names.split(",") if n) if args.names else None
    rec = discover(root, names, args.smoke)
    dest = args.dest or root / "report"
    dest.mkdir(parents=True, exist_ok=True)
    plt = pyplot()
    rep = build(rec, dest, plt)
    written = rep.write()
    figs = [n for n, s in rep.figures.items() if s == "rendered"]
    print(f"wrote {written[0]}")
    print(f"wrote {len(rep.tables)} tables (json and csv) under {dest / 'tables'}")
    print(f"figures rendered: {', '.join(figs) or 'none'}")
    for n, s in rep.figures.items():
        if s != "rendered":
            print(f"figure {n}: {s}")
    missing = [s for s in STAGES if s not in rec.stages]
    if missing:
        print(f"stages without a record: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
