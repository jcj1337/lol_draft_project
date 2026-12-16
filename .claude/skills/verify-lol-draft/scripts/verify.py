"""Drive the lol_draft_project CLIs end to end in isolation and keep the evidence.

    .venv\\Scripts\\python .claude\\skills\\verify-lol-draft\\scripts\\verify.py doctor
    .venv\\Scripts\\python .claude\\skills\\verify-lol-draft\\scripts\\verify.py run recommend
    .venv\\Scripts\\python .claude\\skills\\verify-lol-draft\\scripts\\verify.py run all
    .venv\\Scripts\\python .claude\\skills\\verify-lol-draft\\scripts\\verify.py fixture <dir> [--rows N]
    .venv\\Scripts\\python .claude\\skills\\verify-lol-draft\\scripts\\verify.py cleanup [--run-id ID | --all]

Work (scratch databases, models, exports) lives under %TEMP%\\verify-lol-draft\\<run-id>\\ and is
deleted after each run. Evidence lives under <repo>\\outputs\\verify\\<run-id>\\ and is never deleted.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
PY = REPO / ".venv" / "Scripts" / "python.exe"
REAL_DB = REPO / "data" / "collector" / "drafts.sqlite"
DEFAULT_CSV = REPO / "legacy" / "v1" / "data" / "processed" / "draft_dataset_multiregion_diamondplus_110000.csv"
WORK_ROOT = Path(tempfile.gettempdir()) / "verify-lol-draft"
EVIDENCE_ROOT = REPO / "outputs" / "verify"
MIN_EXPORT_DURATION_SECONDS = 15 * 60
RED_MID_DRAFT = ["--side", "red", "--role", "mid",
                 "--blue", "top=Gnar", "jg=Fizz", "mid=Ahri", "adc=Samira", "sup=Karma",
                 "--red", "top=Urgot", "jg=Naafiri", "adc=Ezreal", "sup=Bard",
                 "--bans", "Zed", "Yasuo"]


class Journey:
    def __init__(self, name: str, run_id: str):
        self.name = name
        self.work = WORK_ROOT / run_id / name
        self.evidence = EVIDENCE_ROOT / run_id / name
        shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True)
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.transcript = (self.evidence / "transcript.txt").open("w", encoding="utf-8")
        self.checks: list[dict] = []

    def sh(self, args: list[str], cwd: Path, env_extra: dict[str, str] | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
        env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8", **(env_extra or {})}
        shown = " ".join(f'"{a}"' if " " in a else a for a in args)
        self.transcript.write(f"$ cd {cwd}\n$ {' '.join(f'{k}={v}' for k, v in (env_extra or {}).items())} {shown}\n")
        t0 = time.time()
        p = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        self.transcript.write(p.stdout + (f"[stderr]\n{p.stderr}" if p.stderr.strip() else "")
                              + f"[exit {p.returncode}, {time.time() - t0:.1f}s]\n\n")
        self.transcript.flush()
        return p

    def check(self, ok: bool, what: str, detail: object = "") -> bool:
        self.checks.append({"ok": bool(ok), "check": what, "detail": str(detail)})
        print(f"  {'PASS' if ok else 'FAIL'}  {what}" + (f"  ({detail})" if detail != "" and not ok else ""))
        return ok

    def finish(self, keep: bool) -> bool:
        ok = bool(self.checks) and all(c["ok"] for c in self.checks)
        (self.evidence / "result.json").write_text(json.dumps(
            {"journey": self.name, "ok": ok, "checks": self.checks, "repo": str(REPO), "work_dir": str(self.work)}, indent=1), encoding="utf-8")
        self.transcript.close()
        if not keep:
            shutil.rmtree(self.work, ignore_errors=True)
        return ok


def git_status() -> str:
    return subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout


def build_fixture(data_dir: Path, rows: int) -> dict:
    """A small collector database with the collector's own schema and rows sampled read-only from the real one."""
    if not REAL_DB.exists():
        raise SystemExit(f"fixture needs the real collector database at {REAL_DB}")
    from legacy.collector.collect_drafts import connect, init_db

    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / "drafts.sqlite"
    dst = connect(out)
    init_db(dst)
    src = sqlite3.connect(f"file:{REAL_DB.as_posix()}?mode=ro", uri=True)
    max_rowid = src.execute("SELECT MAX(rowid) FROM matches").fetchone()[0]
    rowids = sorted({1 + i * (max_rowid - 1) // max(rows - 1, 1) for i in range(rows)})
    for table, where, params in (
        ("matches", f"rowid IN ({','.join('?' * len(rowids))})", rowids),
        ("roster", "1 LIMIT 500", []),
        ("progress", "1 LIMIT 500", []),
        ("skipped", "1 LIMIT 50", []),
        ("meta", "key = 'since'", []),
    ):
        cols = [r[1] for r in src.execute(f"PRAGMA table_info({table})")]
        data = src.execute(f"SELECT {', '.join(cols)} FROM {table} WHERE {where}", params).fetchall()
        dst.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", data)
    dst.commit()
    manifest = {
        "path": str(out),
        "source": str(REAL_DB),
        "source_max_rowid": max_rowid,
        "matches": dst.execute("SELECT COUNT(*) FROM matches").fetchone()[0],
        "export_eligible": dst.execute("SELECT COUNT(*) FROM matches WHERE game_duration >= ?", (MIN_EXPORT_DURATION_SECONDS,)).fetchone()[0],
        "by_crawled_from": dict(dst.execute("SELECT crawled_from, COUNT(*) FROM matches GROUP BY crawled_from").fetchall()),
        "patches": [r[0] for r in dst.execute("SELECT DISTINCT patch FROM matches ORDER BY patch")],
    }
    src.close()
    dst.close()
    return manifest


def parse_rank_table(stdout: str) -> list[str]:
    champs = []
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0].isdigit():
            champs.append(parts[1])
    return champs


def journey_recommend(j: Journey) -> None:
    model = j.work / "model.pkl"
    p = j.sh([str(PY), "-m", "legacy.v2.recommend", "fit", "--csv", str(DEFAULT_CSV), "--model", str(model)], cwd=j.work)
    j.check(p.returncode == 0, "fit exits 0", p.stderr[-500:])
    j.check("Trained on 109490 games (patches 16.1-16.6" in p.stdout, "fit trains on the committed 110k dataset", p.stdout.strip())
    if not j.check(model.exists(), "fit writes the model file"):
        return
    meta = pickle.load(model.open("rb"))["meta"]
    (j.evidence / "model_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    j.check(meta["groups"] == ["champ_role", "matchup", "synergy"], "model has strength, matchup and synergy groups", meta["groups"])

    p = j.sh([str(PY), "-m", "legacy.v2.recommend", "rank", "--model", str(model), *RED_MID_DRAFT], cwd=j.work)
    champs = parse_rank_table(p.stdout)
    j.check(p.returncode == 0, "rank exits 0", p.stderr[-500:])
    j.check(len(champs) >= 10, "rank prints a table of candidates", len(champs))
    j.check(not {"Ahri", "Zed", "Yasuo"} & set(champs), "picked and banned champions are not candidates", champs)
    probs = [float(line.split()[2]) for line in p.stdout.splitlines() if len(line.split()) == 5 and line.split()[0].isdigit()]
    top = probs[:10]
    j.check(top == sorted(top, reverse=True), "top options are sorted by win probability", top)

    p = j.sh([str(PY), "-m", "legacy.v2.recommend", "rank", "--model", str(model), "--side", "blue", "--role", "top", "--red", "top=Garren"], cwd=j.work)
    j.check(p.returncode == 1 and "Did you mean: Garen" in p.stderr + p.stdout, "a misspelled champion exits 1 with a suggestion", (p.stdout + p.stderr).strip())


def journey_collector_status(j: Journey) -> None:
    manifest = build_fixture(j.work / "data" / "collector", rows=3000)
    (j.evidence / "fixture.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "status"], cwd=j.work)
    j.check(p.returncode == 0, "status exits 0", p.stderr[-500:])
    j.check(f"Database: {(j.work / 'data' / 'collector' / 'drafts.sqlite').resolve()}" in p.stdout, "status reads the scratch database, not the real one",
            next((l for l in p.stdout.splitlines() if l.startswith("Database:")), ""))
    lines = p.stdout.splitlines()
    i = lines.index("Matches by ladder crawled:") if "Matches by ladder crawled:" in lines else -1
    reported = {}
    for line in lines[i + 2:i + 4] if i >= 0 else []:
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            reported[parts[0]] = int(parts[1])
    j.check(reported == manifest["by_crawled_from"], "status counts match the fixture", f"{reported} vs {manifest['by_crawled_from']}")


def journey_export_to_recommend(j: Journey) -> None:
    manifest = build_fixture(j.work / "data" / "collector", rows=3000)
    (j.evidence / "fixture.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    csv = j.work / "export.csv"
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "export", "--out", str(csv)], cwd=j.work)
    j.check(p.returncode == 0, "export exits 0", p.stderr[-500:])
    j.check(f"Exported {manifest['export_eligible']} matches" in p.stdout, "export keeps exactly the games of 15 min or more", p.stdout.strip())
    if not j.check(csv.exists(), "export writes the CSV"):
        return
    with csv.open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        n = sum(1 for _ in f)
    j.check(n == manifest["export_eligible"], "CSV row count matches the fixture", f"{n} vs {manifest['export_eligible']}")
    j.check({"match_id", "patch", "blue_top", "red_sup", "blue_win"} <= set(header), "CSV has the columns the models read", header)

    model = j.work / "model.pkl"
    p = j.sh([str(PY), "-m", "legacy.v2.recommend", "fit", "--csv", str(csv), "--model", str(model), "--gamma", "0.7"], cwd=j.work)
    j.check(p.returncode == 0 and f"Trained on {n} games" in p.stdout, "recommend fit trains on the export", p.stdout.strip() + p.stderr[-300:])
    p = j.sh([str(PY), "-m", "legacy.v2.recommend", "rank", "--model", str(model), "--side", "blue", "--role", "adc", "--top", "5"], cwd=j.work)
    j.check(p.returncode == 0 and len(parse_rank_table(p.stdout)) >= 3, "rank works on a model fitted from the export", p.stdout[-400:] + p.stderr[-300:])


def journey_pack_merge(j: Journey) -> None:
    sender, receiver = j.work / "sender", j.work / "receiver"
    manifest = build_fixture(sender / "data" / "collector", rows=1000)
    (j.evidence / "fixture.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    pack = j.work / "pack.sqlite"
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "pack", "--all", "--out", str(pack)], cwd=sender)
    j.check(p.returncode == 0 and f"Packed {manifest['matches']} games" in p.stdout, "pack --all packs every fixture game", p.stdout.strip() + p.stderr[-300:])
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "pack", "--out", str(j.work / "pack2.sqlite")], cwd=sender)
    j.check("No new games since the last pack." in p.stdout, "a second pack finds nothing new", p.stdout.strip())

    receiver.mkdir()
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "merge", str(pack)], cwd=receiver)
    n = manifest["matches"]
    j.check(p.returncode == 0 and f"Added {n} of {n} games" in p.stdout, "merge adds every packed game to an empty database", p.stdout.strip() + p.stderr[-300:])
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "merge", str(pack)], cwd=receiver)
    j.check(f"Added 0 of {n} games" in p.stdout, "merging the same pack again adds nothing", p.stdout.strip())
    rdb = sqlite3.connect(f"file:{(receiver / 'data' / 'collector' / 'drafts.sqlite').as_posix()}?mode=ro", uri=True)
    got = rdb.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    rdb.close()
    j.check(got == n, "the receiving database holds exactly the packed games", f"{got} vs {n}")


def journey_feasibility_extract(j: Journey) -> None:
    manifest = build_fixture(j.work / "data" / "collector", rows=3000)
    (j.evidence / "fixture.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    out = j.work / "arrays"
    p = j.sh([str(PY), str(REPO / "scripts" / "feasibility_audit" / "extract.py"), manifest["path"], str(out)],
             cwd=j.work, env_extra={"PYTHONHASHSEED": "0"})
    j.check(p.returncode == 0, "extract exits 0", p.stderr[-500:])
    if not j.check((out / "meta.json").exists(), "extract writes meta.json"):
        return
    meta = json.loads((out / "meta.json").read_text())
    shutil.copy(out / "meta.json", j.evidence / "extract_meta.json")
    j.check(meta["N"] == manifest["matches"], "extract reads every fixture game", f"{meta['N']} vs {manifest['matches']}")
    j.check(all(v == 0 for v in meta["bad"].values()), "no integrity failures", meta["bad"])
    import numpy as np
    champ = np.load(out / "champ.npy", mmap_mode="r")
    j.check(champ.shape == (manifest["matches"], 10) and int(champ.max()) < 255, "champion array has one valid index per pick", champ.shape)


def journey_collect_no_key(j: Journey) -> None:
    p = j.sh([str(PY), "-m", "legacy.collector.collect_drafts", "collect", "--regions", "EUROPE", "--max-minutes", "0.2"], cwd=j.work, timeout=120)
    j.check(p.returncode == 1, "collect without a key exits 1", p.returncode)
    j.check(f"No RIOT_API_KEY found in {(j.work / '.env').resolve()}" in p.stderr, "collect looks for .env in its own working directory and reports it missing", p.stderr[-300:])
    db = j.work / "data" / "collector" / "drafts.sqlite"
    if db.exists():
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        n = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0] if "matches" in tables else 0
        conn.close()
    else:
        n = 0
    j.check(n == 0, "no matches are stored without a key", n)


JOURNEYS = {
    "recommend": journey_recommend,
    "collector-status": journey_collector_status,
    "export-to-recommend": journey_export_to_recommend,
    "pack-merge": journey_pack_merge,
    "feasibility-extract": journey_feasibility_extract,
    "collect-no-key": journey_collect_no_key,
}


def collector_processes() -> list[str]:
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'collect_(drafts|emerald)' } "
          "| ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")
    p = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return [l for l in p.stdout.splitlines() if l.strip() and "Get-CimInstance" not in l]


def free_ram_gb() -> float:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MemoryStatus()
    m.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def cmd_doctor(_: argparse.Namespace) -> int:
    failures = 0

    def line(ok: bool | None, what: str) -> None:
        nonlocal failures
        failures += ok is False
        print(f"{'INFO' if ok is None else 'PASS' if ok else 'FAIL'}  {what}")

    line(PY.exists(), f"project python at {PY}")
    p = subprocess.run([str(PY), "-c", "import numpy, pandas, sklearn, scipy, torch; print(torch.__version__, torch.cuda.is_available())"],
                       capture_output=True, text=True, cwd=REPO)
    line(p.returncode == 0, f"numpy, pandas, sklearn, scipy and torch import (torch, cuda: {p.stdout.strip() or p.stderr.strip()[-200:]})")
    line(DEFAULT_CSV.exists(), f"committed 110k dataset at {DEFAULT_CSV.relative_to(REPO)}")
    line(REAL_DB.exists(), f"real collector database at {REAL_DB.relative_to(REPO)} (only the fixture builder reads it, read-only)")
    procs = collector_processes()
    line(None, "collector running: " + ("; ".join(procs) if procs else "no"))
    ram = free_ram_gb()
    line(ram >= 1.5, f"free RAM {ram:.1f} GB (journeys need about 1 GB)")
    stale = sorted(p.name for p in WORK_ROOT.iterdir()) if WORK_ROOT.exists() else []
    line(None, f"leftover work dirs under {WORK_ROOT}: {', '.join(stale) if stale else 'none'}")
    line(None, f"evidence root {EVIDENCE_ROOT}")
    return 1 if failures else 0


def cmd_run(args: argparse.Namespace) -> int:
    names = list(JOURNEYS) if args.journey == "all" else [args.journey]
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    before = git_status()
    results = {}
    for name in names:
        print(f"[{name}]")
        j = Journey(name, run_id)
        try:
            JOURNEYS[name](j)
        except Exception as e:  # a crashed journey is a failed journey, with its evidence kept
            j.check(False, "journey ran to completion", repr(e))
        finally:
            results[name] = j.finish(args.keep)
    after = git_status()
    repo_ok = before == after
    print(f"  {'PASS' if repo_ok else 'FAIL'}  the repo working tree is unchanged by the run")
    (EVIDENCE_ROOT / run_id / "summary.json").write_text(json.dumps(
        {"run_id": run_id, "journeys": results, "repo_unchanged": repo_ok, "git_status_before": before, "git_status_after": after}, indent=1), encoding="utf-8")
    print(f"\nEvidence: {EVIDENCE_ROOT / run_id}")
    if not args.keep:
        shutil.rmtree(WORK_ROOT / run_id, ignore_errors=True)
    return 0 if repo_ok and all(results.values()) else 1


def cmd_fixture(args: argparse.Namespace) -> int:
    print(json.dumps(build_fixture(Path(args.dir) / "data" / "collector", args.rows), indent=1))
    print(f"Run collector commands from {Path(args.dir).resolve()} with PYTHONPATH={REPO}")
    return 0


def cmd_cleanup(args: argparse.Namespace) -> int:
    targets = [WORK_ROOT / args.run_id] if args.run_id else ([WORK_ROOT] if args.all else [])
    if not targets:
        raise SystemExit("give --run-id ID or --all")
    for t in targets:
        shutil.rmtree(t, ignore_errors=True)
        print(f"removed {t}" if not t.exists() else f"could not remove {t}")
    print(f"evidence kept under {EVIDENCE_ROOT}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor").set_defaults(func=cmd_doctor)
    p = sub.add_parser("run")
    p.add_argument("journey", choices=[*JOURNEYS, "all"])
    p.add_argument("--run-id")
    p.add_argument("--keep", action="store_true", help="keep the work dir for inspection")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("fixture")
    p.add_argument("dir")
    p.add_argument("--rows", type=int, default=3000)
    p.set_defaults(func=cmd_fixture)
    p = sub.add_parser("cleanup")
    p.add_argument("--run-id")
    p.add_argument("--all", action="store_true")
    p.set_defaults(func=cmd_cleanup)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
