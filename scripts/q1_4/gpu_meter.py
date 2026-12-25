"""A GPU time budget shared by processes, one file per session (docs/research/Q1.4_M6.md §C5).

m6_torch.Meter kept every session in one file, and each process rewrote it from the position it took on starting, so the
process that started first dropped the sessions of every process that started after it (checkpoint B, B17). Here each
session owns its file and reads the others' only, so two processes can never overwrite each other's time. m6_torch.Meter
stays as it is, because every network fingerprint carries the hash of m6_torch.py.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from scripts.q1_4.m6_torch import HEARTBEAT_SECONDS, BudgetSpent, replace


class Meter:
    """Time runs from entering the context, which must happen before the first CUDA call, to leaving it. A process that
    dies is charged up to its last heartbeat plus one interval."""

    def __init__(self, folder: Path, limit_seconds: float, what: str, clock=time.perf_counter):
        self.folder, self.limit, self.what, self.clock = Path(folder), float(limit_seconds), what, clock
        self.file = self.began = self.beat = None

    def sessions(self) -> list[dict]:
        if not self.folder.exists():
            return []
        return sorted((json.loads(p.read_text(encoding="utf-8")) for p in self.folder.glob("*.json")), key=lambda s: (s["started"], s["pid"]))

    def _others(self) -> float:
        return sum(s["seconds"] for s in self.sessions() if self.file is None or s["file"] != self.file.name)

    def used(self) -> float:
        return self._others() + (0.0 if self.began is None else self.clock() - self.began)

    def _write(self, closed: bool) -> None:
        seconds = self.clock() - self.began + (0 if closed else HEARTBEAT_SECONDS)
        row = {"what": self.what, "started": self.started, "pid": os.getpid(), "file": self.file.name, "seconds": round(seconds, 1), "closed": closed}
        tmp = self.file.with_name(self.file.name + ".tmp")
        tmp.write_text(json.dumps(row, indent=1), encoding="utf-8")
        replace(tmp, self.file)
        self.others, self.beat = self._others(), self.clock()

    def __enter__(self) -> "Meter":
        if self.used() >= self.limit:
            raise BudgetSpent(f"the GPU budget of {self.limit:.0f} s is spent")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.started = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.file = self.folder / f"{self.started.replace(':', '')}_{os.getpid()}_{id(self):x}.json"
        self.began = self.clock()
        self._write(False)
        return self

    def check(self) -> None:
        """Raises BudgetSpent once every session's time together reaches the budget. Other sessions are read at each
        heartbeat, not at every call."""
        if self.clock() - self.beat > HEARTBEAT_SECONDS:
            self._write(False)
        if self.others + self.clock() - self.began >= self.limit:
            raise BudgetSpent(f"the GPU budget of {self.limit:.0f} s is spent")

    def __exit__(self, *_) -> None:
        self._write(True)
        self.began = None

    def summary(self) -> dict:
        rows = self.sessions()
        return {"total": round(sum(s["seconds"] for s in rows), 1), "budget": self.limit, "sessions": rows}
