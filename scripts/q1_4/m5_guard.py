"""Checkpoint C2.1's execution safeguards for M5 (docs/research/Q1.4_M5.md, C21.4 and C21.5; D-121, D-122).

Resources (D-121). A Policy caps what one process may hold and what the machine must keep free. Windows' WDDM
driver charges every CUDA allocation to the process's private commit but not to its working set, so a GPU
process is judged on its private working set (resident pages no one else shares) and its dedicated and shared
GPU memory, with a looser commit cap; a CPU process keeps the project's 1,500 MB private-commit rule.
preflight() refuses to start below the policy's available physical memory (exit 6). Watchdog.poll(), called at
every optimizer iteration, samples at most every POLL_SECONDS and raises Interrupt when the pause file exists,
when the machine's available memory falls below the run threshold, or when the process exceeds a cap; the fit
saves a checkpoint first, so the run can resume. A reading the policy needs and cannot get is a violation too (D-141):
preflight() refuses to start and poll() interrupts after MISSING_TRIES attempts, so a broken sensor never passes for a
healthy one. Windows is the only platform with these readings; elsewhere the policy is not enforced and the record says so.

Plans, the ledger and gates (D-122). A plan (JSON) lists experiments in order, each with an id, the module and
arguments of the command that runs it, and optionally "estimate_hours" and a "purpose". The plan's optional "code"
and "data" list repo-relative files (the code that computes results; dataset manifests and upstream artifacts).
By default an experiment requires every experiment listed before it; it is independent of one only if its entry
names it under "independent_of" with a rationale. plan_fingerprints() gives each experiment's expected
fingerprint: the SHA-256 of its plan entry (id, module and args, not its purpose or estimate), of the code files,
of each data file, and of the fingerprints of the experiments it requires. A change anywhere upstream therefore
changes the fingerprint of everything downstream, while an experiment declared independent of the changed one
keeps its own. The plan's name is not part of it, so two plans that share a ledger and an entry share its result.

The ledger keeps one JSON per experiment: its state (running, completed, failed, interrupted, crashed), the
fingerprint it ran under, process id, times, exit code, failed checks and earlier attempts. A result is current
when its recorded fingerprint equals the expected one; stale_reasons() says why it is not. gate() lets an
experiment start only if every experiment it requires is completed and current. It reports an experiment already
completed and current as done (no duplicate run), lets a stale one run again, and refuses one that a live process
is running. The ledger lives on disk, so the gate holds across separate invocations.

Exit codes, shared by scripts.q1_4.m5 and scripts.q1_4.m5_queue: EXIT_OK 0 (also an experiment already
completed), EXIT_FAILED 1 (a hard check failed), 2 (usage, from argparse), EXIT_BLOCKED 3 (a gate refused),
EXIT_INTERRUPTED 4 (paused, Ctrl+C or the watchdog; resumable), EXIT_CRASHED 5 (an exception, with its traceback
in the ledger's failure log), EXIT_RESOURCES 6 (not enough free memory to start).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import NamedTuple

EXIT_OK, EXIT_FAILED, EXIT_BLOCKED, EXIT_INTERRUPTED, EXIT_CRASHED, EXIT_RESOURCES = 0, 1, 3, 4, 5, 6
REPO = Path(__file__).resolve().parents[2]
PAUSE_FILE = Path("outputs/q1_4/m5/PAUSE")
POLL_SECONDS = 10.0
GPU_POLL_SECONDS = 60.0
MISSING_TRIES, MISSING_WAIT = 5, 1.0
ENFORCED = os.name == "nt"
STATES = ("running", "completed", "failed", "interrupted", "crashed")


class Policy(NamedTuple):
    """Caps on one process and the free memory the machine must keep, in MB. None: not checked."""
    name: str
    private_commit_mb: int | None
    private_ws_mb: int | None
    gpu_dedicated_mb: int | None
    gpu_shared_mb: int | None
    device_free_mb: int | None
    start_available_mb: int
    run_available_mb: int


# D-121. CPU: C2's full fit peaked at 1,042 MB commit and 507 MB private working set. GPU: C2's full-fold GPU
# objective peaked at 3,901 MB commit, 1,994 MB private working set and 946 MB allocated on the device.
CPU_POLICY = Policy("cpu", 1_500, 1_200, None, None, None, 3_000, 2_000)
GPU_POLICY = Policy("gpu", 4_600, 2_600, 3_000, 256, 2_000, 5_000, 3_000)


class Interrupt(Exception):
    """A request to stop at a safe point: the pause file, the watchdog, or Ctrl+C turned into one."""


class ResourceError(SystemExit):
    def __init__(self, message: str):
        super().__init__(EXIT_RESOURCES)
        self.message = message


def process_memory() -> dict:
    """This process's private commit, peak private commit, working set, peak working set and private working set
    in MB (PROCESS_MEMORY_COUNTERS_EX2); {} off Windows."""
    if os.name != "nt":
        return {}
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage", "PrivateWorkingSetSize", "SharedCommitUsage")]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    get(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    mb = (lambda x: round(x / 2 ** 20))
    return {"private_mb": mb(c.PagefileUsage), "peak_private_mb": mb(c.PeakPagefileUsage), "working_set_mb": mb(c.WorkingSetSize),
            "peak_working_set_mb": mb(c.PeakWorkingSetSize), "private_working_set_mb": mb(c.PrivateWorkingSetSize)}


def system_memory() -> dict:
    """The machine's available and total physical memory and its commit charge and limit, in MB; {} off Windows."""
    if os.name != "nt":
        return {}

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
            "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
            "ullAvailExtendedVirtual")]

    st = Status()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    mb = (lambda x: round(x / 2 ** 20))
    return {"available_mb": mb(st.ullAvailPhys), "total_mb": mb(st.ullTotalPhys), "commit_limit_mb": mb(st.ullTotalPageFile),
            "commit_mb": mb(st.ullTotalPageFile - st.ullAvailPageFile)}


def gpu_process_memory(pid: int | None = None) -> dict | None:
    """This process's dedicated and shared GPU memory in MB from Windows' "GPU Process Memory" counters, summed over
    its adapters; None when the counters cannot be read."""
    if os.name != "nt":
        return None
    pid = os.getpid() if pid is None else pid
    try:
        pdh = ctypes.windll.pdh
        out = {}
        for name, counter in (("dedicated_mb", "Dedicated Usage"), ("shared_mb", "Shared Usage")):
            query, handle = ctypes.c_void_p(), ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
                return None
            try:
                path = f"\\GPU Process Memory(pid_{pid}_*)\\{counter}"
                if pdh.PdhAddEnglishCounterW(query, ctypes.c_wchar_p(path), None, ctypes.byref(handle)) != 0:
                    return None
                if pdh.PdhCollectQueryData(query) != 0:
                    return None
                size, count = ctypes.c_ulong(0), ctypes.c_ulong(0)
                pdh.PdhGetFormattedCounterArrayW(handle, 0x00000400, ctypes.byref(size), ctypes.byref(count), None)
                if size.value == 0:
                    return None
                buf = (ctypes.c_byte * size.value)()

                class Value(ctypes.Structure):
                    _fields_ = [("CStatus", ctypes.c_ulong), ("pad", ctypes.c_ulong), ("value", ctypes.c_longlong)]

                class Item(ctypes.Structure):
                    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", Value)]

                if pdh.PdhGetFormattedCounterArrayW(handle, 0x00000400, ctypes.byref(size), ctypes.byref(count), buf) != 0:
                    return None
                items = ctypes.cast(buf, ctypes.POINTER(Item))
                if any(items[i].FmtValue.CStatus not in (0, 1) for i in range(count.value)):
                    return None
                out[name] = round(sum(items[i].FmtValue.value for i in range(count.value)) / 2 ** 20)
            finally:
                pdh.PdhCloseQuery(query)
        return out
    except (OSError, AttributeError):
        return None


def device_free_mb() -> int | None:
    """Free dedicated memory on CUDA device 0 by torch's count, if torch is already imported with CUDA running."""
    import sys
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return round(torch.cuda.mem_get_info(0)[0] / 2 ** 20)


def cuda_active() -> bool:
    """Whether this process holds a CUDA context, from which point its GPU counters must read."""
    import sys
    torch = sys.modules.get("torch")
    return torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized()


def positive(reading: dict | None, key: str) -> bool:
    return bool(reading) and isinstance(reading.get(key), (int, float)) and reading[key] > 0


def preflight(policy: Policy, system=system_memory, enforced: bool = ENFORCED) -> dict:
    """The machine's memory if it has at least policy.start_available_mb available, else ResourceError (exit 6). Where
    the policy is enforced, a missing reading refuses the start as too little memory does."""
    s = system()
    if enforced and not positive(s, "available_mb"):
        raise ResourceError(f"the machine's available memory could not be read ({s}); the {policy.name} policy needs it to start")
    if s and s["available_mb"] < policy.start_available_mb:
        raise ResourceError(f"{s['available_mb']:,} MB of physical memory available; the {policy.name} policy needs "
                            f"{policy.start_available_mb:,} MB to start (D-121). Close other programs and retry.")
    return s


def pause_requested(path: Path | None = None) -> bool:
    return Path(PAUSE_FILE if path is None else path).exists()


class Watchdog:
    """poll() raises Interrupt at the first violation of the policy or when the pause file exists. Memory is sampled
    at most every POLL_SECONDS (GPU counters every GPU_POLL_SECONDS); the pause file is checked on every call.
    enforced makes a missing mandatory reading a violation: the machine's available memory, the process's commit and
    private working set, and, once active() says the process holds a CUDA context, its dedicated GPU memory and the
    device's free memory. The memory sources can be replaced, for tests."""

    def __init__(self, policy: Policy, pause_file: Path | None = None, process=process_memory, system=system_memory,
                 gpu=gpu_process_memory, device=device_free_mb, clock=time.monotonic, active=cuda_active,
                 enforced: bool = ENFORCED, wait=time.sleep):
        self.policy, self.pause_file = policy, Path(PAUSE_FILE if pause_file is None else pause_file)
        self.process, self.system, self.gpu, self.device, self.clock = process, system, gpu, device, clock
        self.active, self.enforced, self.wait = active, enforced, wait
        self.complete, self.complete_gpu, self.retries = 0, 0, 0
        self._last, self._last_gpu = None, None
        self.samples: list[dict] = []
        self.peak = {"private_working_set_mb": 0, "gpu_dedicated_mb": 0, "gpu_shared_mb": 0}
        self.lowest_available_mb = None

    def _read(self, source, valid):
        """source()'s reading, read again up to MISSING_TRIES times while valid(reading) is False."""
        out = source()
        for _ in range(MISSING_TRIES - 1 if self.enforced else 0):
            if valid(out):
                break
            self.retries += 1
            self.wait(MISSING_WAIT)
            out = source()
        return out

    def violation(self, force: bool = False) -> str | None:
        if pause_requested(self.pause_file):
            return f"pause requested ({self.pause_file} exists)"
        now = self.clock()
        if not force and self._last is not None and now - self._last < POLL_SECONDS:
            return None
        self._last = now
        pol = self.policy
        process_keys = [k for k, cap in (("private_mb", pol.private_commit_mb), ("private_working_set_mb", pol.private_ws_mb)) if cap is not None]
        p = self._read(self.process, lambda r: all(positive(r, k) for k in process_keys))
        s = self._read(self.system, lambda r: positive(r, "available_mb"))
        missing = [k for k in process_keys if not positive(p, k)] + ([] if positive(s, "available_mb") else ["available_mb"])
        if self.enforced and missing:
            return f"mandatory measurements missing after {MISSING_TRIES} tries: {', '.join(missing)} (D-141)"
        sample = {"t": round(now, 1), **p, **{f"system_{k}": v for k, v in s.items()}}
        if s:
            self.lowest_available_mb = s["available_mb"] if self.lowest_available_mb is None else min(self.lowest_available_mb, s["available_mb"])
            if s["available_mb"] < pol.run_available_mb:
                return f"available physical memory {s['available_mb']:,} MB below the {pol.name} policy's {pol.run_available_mb:,} MB"
        if p:
            self.peak["private_working_set_mb"] = max(self.peak["private_working_set_mb"], p["private_working_set_mb"])
            if pol.private_commit_mb is not None and p["private_mb"] > pol.private_commit_mb:
                return f"private commit {p['private_mb']:,} MB above the {pol.name} policy's {pol.private_commit_mb:,} MB"
            if pol.private_ws_mb is not None and p["private_working_set_mb"] > pol.private_ws_mb:
                return f"private working set {p['private_working_set_mb']:,} MB above the {pol.name} policy's {pol.private_ws_mb:,} MB"
        if pol.gpu_dedicated_mb is not None and (force or self._last_gpu is None or now - self._last_gpu >= GPU_POLL_SECONDS):
            self._last_gpu = now
            due = bool(self.active())
            g = self._read(self.gpu, lambda r: not due or positive(r, "dedicated_mb") and r.get("shared_mb") is not None)
            free = self._read(self.device, lambda r: not due or r is not None)
            missing = [k for k, ok in (("gpu dedicated_mb", positive(g, "dedicated_mb")), ("gpu shared_mb", bool(g) and g.get("shared_mb") is not None),
                                       ("device_free_mb", free is not None)) if not ok]
            if self.enforced and due and missing:
                return f"mandatory measurements missing after {MISSING_TRIES} tries: {', '.join(missing)} (D-141)"
            self.complete_gpu += due and not missing
            sample.update(gpu=g, device_free_mb=free)
            if g:
                self.peak["gpu_dedicated_mb"] = max(self.peak["gpu_dedicated_mb"], g["dedicated_mb"])
                self.peak["gpu_shared_mb"] = max(self.peak["gpu_shared_mb"], g["shared_mb"])
                if g["dedicated_mb"] > pol.gpu_dedicated_mb:
                    return f"dedicated GPU memory {g['dedicated_mb']:,} MB above the policy's {pol.gpu_dedicated_mb:,} MB"
                if g["shared_mb"] > pol.gpu_shared_mb:
                    return f"shared GPU memory {g['shared_mb']:,} MB above the policy's {pol.gpu_shared_mb:,} MB (VRAM spilled to RAM)"
            if free is not None and pol.device_free_mb is not None and free < pol.device_free_mb:
                return f"{free:,} MB free on the GPU, below the policy's {pol.device_free_mb:,} MB (another program needs it)"
        self.complete += not [k for k in process_keys if not positive(p, k)] and positive(s, "available_mb")
        self.samples.append(sample)
        del self.samples[:-50]
        return None

    def poll(self) -> None:
        reason = self.violation()
        if reason:
            raise Interrupt(reason)

    def check_now(self, where: str) -> None:
        reason = self.violation(force=True)
        if reason:
            raise Interrupt(f"{reason} ({where})")

    def checks(self) -> list[dict]:
        """Hard checks that the caps rest on real readings: at least one complete sample, and one of the GPU's when this
        process used CUDA. Empty where the policy is not enforced."""
        if not self.enforced:
            return []
        out = [{"check": f"watchdog: complete samples of every mandatory measurement ({self.policy.name} policy)", "value": self.complete,
                "expected": "at least 1", "ok": self.complete >= 1}]
        if self.policy.gpu_dedicated_mb is not None and self.active():
            out.append({"check": "watchdog: complete GPU samples while CUDA was active", "value": self.complete_gpu,
                        "expected": "at least 1", "ok": self.complete_gpu >= 1})
        return out

    def summary(self) -> dict:
        return {"enforced": self.enforced, "complete_samples": self.complete, "complete_gpu_samples": self.complete_gpu,
                "missing_reading_retries": self.retries, "policy": self.policy._asdict(), "peak": self.peak, "lowest_available_mb": self.lowest_available_mb,
                "last": self.samples[-1] if self.samples else None}


# Plans, the ledger and gates.

def file_sha(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(path: Path) -> dict:
    """A validated plan: unique ids, every independent_of naming an earlier experiment with a nonempty rationale,
    "code" and "data" lists of paths (default []), estimate_hours a number >= 0 and purpose a string when given."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "ledger", "experiments"):
        if key not in plan:
            raise ValueError(f"plan {path} has no {key!r}")
    for key in ("code", "data"):
        plan.setdefault(key, [])
        if not isinstance(plan[key], list) or not all(isinstance(p, str) for p in plan[key]):
            raise ValueError(f"plan {path}: {key!r} must be a list of paths")
    seen = []
    for e in plan["experiments"]:
        if e["id"] in seen:
            raise ValueError(f"plan {path}: experiment {e['id']!r} is listed twice")
        hours = e.get("estimate_hours", 0)
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours < 0:
            raise ValueError(f"plan {path}: {e['id']!r} has estimate_hours {hours!r}; it must be a number >= 0")
        if not isinstance(e.get("purpose", ""), str):
            raise ValueError(f"plan {path}: {e['id']!r} has a purpose that is not a string")
        for other, why in e.get("independent_of", {}).items():
            if other not in seen:
                raise ValueError(f"plan {path}: {e['id']!r} declares independence of {other!r}, which is not listed before it")
            if not str(why).strip():
                raise ValueError(f"plan {path}: {e['id']!r} declares independence of {other!r} without a rationale")
        seen.append(e["id"])
    plan["path"] = str(path)
    return plan


def entry(plan: dict, exp_id: str) -> dict:
    for e in plan["experiments"]:
        if e["id"] == exp_id:
            return e
    raise ValueError(f"experiment {exp_id!r} is not in plan {plan['path']}")


def requires(plan: dict, exp_id: str) -> list[str]:
    """The experiments exp_id requires: every one listed before it, less those it is declared independent of."""
    before = []
    for e in plan["experiments"]:
        if e["id"] == exp_id:
            free = set(e.get("independent_of", {}))
            return [x for x in before if x not in free]
        before.append(e["id"])
    raise ValueError(f"experiment {exp_id!r} is not in plan {plan['path']}")


def fingerprint_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def plan_fingerprints(plan: dict) -> dict[str, dict]:
    """Each experiment's expected fingerprint, in plan order: its entry (id, module, args), the plan's code files, its
    data files (a missing file counts as None), and the fingerprint of every experiment it requires."""
    code = fingerprint_sha({p: file_sha(REPO / p) for p in plan["code"]})
    data = {p: file_sha(REPO / p) for p in plan["data"]}
    fps: dict[str, dict] = {}
    for e in plan["experiments"]:
        fps[e["id"]] = {"entry_sha256": fingerprint_sha({k: e[k] for k in ("id", "module", "args")}),
                        "code_sha256": code, "data": dict(data),
                        "requires": {r: fingerprint_sha(fps[r]) for r in requires(plan, e["id"])}}
    return fps


def stale_reasons(recorded: dict | None, expected: dict) -> list[str]:
    """Why a result recorded under fingerprint `recorded` does not hold under `expected`; [] when it is current."""
    if not isinstance(recorded, dict) or set(recorded) != set(expected):
        return ["recorded under an older fingerprint format"]
    reasons = []
    if recorded["entry_sha256"] != expected["entry_sha256"]:
        reasons.append("its plan entry changed")
    if recorded["code_sha256"] != expected["code_sha256"]:
        reasons.append("code changed")
    old, new = recorded["data"], expected["data"]
    reasons += [f"data changed: {p}" for p in sorted(set(old) | set(new)) if old.get(p) != new.get(p)]
    old, new = recorded["requires"], expected["requires"]
    for words, ids in (("upstream {} changed", [r for r in new if r in old and old[r] != new[r]]),
                       ("now requires {}", [r for r in new if r not in old]),
                       ("no longer requires {}", [r for r in old if r not in new])):
        if ids:
            reasons.append(words.format(", ".join(ids)))
    return reasons


def requirement_problem(ledger: Ledger, req: str, fps: dict[str, dict]) -> str | None:
    """Why requirement req does not hold now, phrased to follow "requires"; None when it is completed and current."""
    r = ledger.get(req)
    if r is None:
        return f"{req}, which has not run"
    if r["state"] != "completed":
        checks = r.get("failed_checks") or []
        return f"{req}, which is {r['state']}" + (f" ({', '.join(checks[:3])})" if checks else "")
    if r.get("fingerprint") != fps[req]:
        why = "; ".join(stale_reasons(r.get("fingerprint"), fps[req]))
        return f"{req}, which completed under an outdated configuration ({why}); rerun it first"
    return None


def pid_alive(pid: int | None) -> bool:
    """Whether the process still runs. On Linux a finished child that its parent has not waited for yet (a zombie, state Z)
    still answers signal 0, and it counts as exited."""
    if not pid:
        return False
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    try:
        # "pid (name) state ...", and the name may hold spaces and parentheses.
        return Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()[0] != "Z"
    except (OSError, IndexError):
        return True


class Ledger:
    """One JSON per experiment under root, written by atomic replace. Reading creates nothing."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, exp_id: str) -> Path:
        return self.root / f"{exp_id.replace('/', '__')}.json"

    def get(self, exp_id: str) -> dict | None:
        p = self.path(exp_id)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, exp_id: str, record: dict) -> None:
        p = self.path(exp_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        for attempt in range(40):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                # Windows refuses to replace a file another process has open, e.g. --status or --pause reading it.
                if attempt == 39:
                    raise
                time.sleep(0.05)

    def begin(self, exp_id: str, fp: dict, argv: list[str]) -> dict:
        old = self.get(exp_id)
        history = (old or {}).get("history", []) + ([{k: v for k, v in old.items() if k != "history"}] if old else [])
        record = {"id": exp_id, "state": "running", "fingerprint": fp, "pid": os.getpid(), "argv": argv,
                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "finished_at": None, "exit_code": None,
                  "failed_checks": [], "reason": None, "history": history[-20:]}
        self.put(exp_id, record)
        return record

    def finish(self, exp_id: str, state: str, exit_code: int, failed_checks=(), reason: str | None = None,
               extra: dict | None = None) -> dict:
        if state not in STATES:
            raise ValueError(f"unknown state {state!r}")
        record = self.get(exp_id) or {"id": exp_id, "history": []}
        record.update(state=state, exit_code=exit_code, failed_checks=list(failed_checks), reason=reason,
                      finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {}))
        self.put(exp_id, record)
        return record

    def crash_log(self, exp_id: str) -> Path:
        p = self.root / "failures" / f"{exp_id.replace('/', '__')}_{time.strftime('%Y%m%dT%H%M%S')}.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(traceback.format_exc(), encoding="utf-8")
        return p


class Gate(NamedTuple):
    action: str          # "run", "done" or "blocked"
    reason: str
    exit_code: int


def gate(ledger: Ledger, plan: dict, exp_id: str, fps: dict[str, dict], rerun: bool = False) -> Gate:
    """Whether exp_id may start now, given every experiment's expected fingerprint (plan_fingerprints). done:
    completed under its current fingerprint (exit 0, nothing runs) unless rerun. blocked (exit 3): a live process is
    running it, or a required experiment is not completed under its current fingerprint. A result completed under an
    outdated fingerprint runs again. A record left "running" by a dead process is marked interrupted first."""
    own = ledger.get(exp_id)
    if own and own["state"] == "running":
        if pid_alive(own.get("pid")) and own.get("pid") != os.getpid():
            return Gate("blocked", f"{exp_id} is already running in process {own['pid']}", EXIT_BLOCKED)
        ledger.finish(exp_id, "interrupted", EXIT_INTERRUPTED, reason=f"process {own.get('pid')} ended without recording an outcome")
        own = ledger.get(exp_id)
    note = ""
    if own and own["state"] == "completed":
        if own.get("fingerprint") != fps[exp_id]:
            note = f"; {exp_id}'s own result is outdated ({'; '.join(stale_reasons(own.get('fingerprint'), fps[exp_id]))})"
        elif rerun:
            note = "; rerun requested"
        else:
            return Gate("done", f"{exp_id} already completed under its current fingerprint at {own.get('finished_at')}", EXIT_OK)
    for req in requires(plan, exp_id):
        problem = requirement_problem(ledger, req, fps)
        if problem:
            return Gate("blocked", f"{exp_id} requires {problem}{note}", EXIT_BLOCKED)
    return Gate("run", f"every requirement is completed under its current fingerprint{note}", EXIT_OK)
