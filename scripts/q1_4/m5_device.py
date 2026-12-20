"""Checkpoint C2's full-scale device measurement: M5.1's objective (k = 8, kappa_F = 1, at the spectral start of the
selected LR3) on the whole training fold, on one device per process, with the host memory the process holds
(docs/research/Q1.4_M5.md, C2). The benchmark of scripts.q1_4.m5 runs on the 1M-game subsample; this measures the
pass the full fit and checkpoint D would repeat, so the full fit's device is chosen from it.

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_device --device cpu|cuda [--calls 5] [--threads 6] [--root data/arrays] [--out outputs/q1_4]

Writes outputs/q1_4/m5/c2/device_<device>.json: seconds per objective call (median and range), the GPU's split
between moving theta to the device, computing and moving F and the gradient back, and the host memory after setup,
after the pass is built and after the calls. Memory is reported three ways, because on Windows' WDDM driver model a
CUDA allocation is charged to the process's private commit: private commit (what the project's 1,500 MB hard check
reads), working set, and private working set, the resident pages no other process shares. On CUDA the objective
is also computed on the CPU at the same point, after the memory snapshots, and the two are compared.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_torch, tune
from src import dataset, lowrank


def memory() -> dict:
    """Private commit, working set and private working set of this process in MB, with their peaks where Windows
    keeps one (PROCESS_MEMORY_COUNTERS_EX2); {} off Windows."""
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


def measure(args) -> dict:
    t0 = time.time()
    out = {"device": args.device, "threads": args.threads, "calls": args.calls, "memory": {"start": memory()}}
    if args.device == "cuda" and not m5_torch.available("cuda"):
        raise SystemExit("--device cuda, but torch reports no CUDA device")
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    s = m5.make_setup(data, reference, args.threads)
    out["memory"]["setup"] = memory()
    tuning = json.loads((args.out / "tuning.json").read_text(encoding="utf-8"))
    key3 = tuning["finals"]["LR3"]["key"]
    theta3 = tune.Store(args.out / "fits").theta(key3)
    spec = m5.spec_for(s, m5.Config("M51", k=8))
    phi = m5.spectral_start(spec, m5.Reference(theta3, key3, s.games_sha))[0]
    problem = m5.train_problem(s, spec)
    data_pass = lowrank.cpu_pass(problem, args.threads) if args.device == "cpu" else m5_torch.DevicePass(problem, "cuda")
    out["memory"]["pass_built"] = memory()
    seconds = []
    for _ in range(args.calls):
        t = time.perf_counter()
        f, g = lowrank.objective(spec, data_pass, phi)
        seconds.append(time.perf_counter() - t)
    out["memory"]["after_calls"] = memory()
    out.update(games=len(data.train.y), lr3=key3, f=f, seconds=seconds, median_seconds=statistics.median(seconds),
               steady_median_seconds=statistics.median(seconds[1:]) if len(seconds) > 1 else None)
    if args.device == "cuda":
        import torch
        out["device_seconds_per_pass"] = {k: (v / data_pass.timing["calls"] if k != "calls" else v) for k, v in data_pass.timing.items()}
        out["device_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
        out["device_reserved_mb"] = torch.cuda.memory_reserved() / 2 ** 20
        out["versions"] = m5_torch.versions()
        f_cpu, g_cpu = lowrank.objective(spec, lowrank.cpu_pass(problem, args.threads), phi)
        out["agreement"] = {"f_relative": abs(f - f_cpu) / abs(f_cpu),
                            "gradient_ratio": float(np.max(np.abs(g - g_cpu) / (m5.GPU_RELATIVE * np.abs(g_cpu) + m5.GPU_ABSOLUTE)))}
    out["seconds_total"] = round(time.time() - t0, 1)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "cuda"), required=True)
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args(argv)
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    r = measure(args)
    path = args.out / "m5" / "c2" / f"device_{args.device}.json"
    m5._write(path, r)
    print(json.dumps({k: r[k] for k in ("device", "median_seconds", "steady_median_seconds", "memory")}, indent=1))
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
