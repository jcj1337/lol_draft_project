"""Checkpoint C2's probe of what a CUDA process costs in host memory on this machine (docs/research/Q1.4_M5.md, C2.2):
private commit, working set and private working set after each step of starting CUDA and allocating on the device.
Under Windows' WDDM driver model a device allocation is charged to the process's private commit.

    python -m scripts.q1_4.m5_cuda_memory

Writes outputs/q1_4/m5/c2/cuda_memory.json. Reads no data.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.q1_4 import m5
from scripts.q1_4.m5_device import memory

TENSOR_MB = 640


def main() -> None:
    steps = [("numpy and scipy imported", memory())]
    import torch
    steps.append(("torch imported", memory()))
    torch.cuda.is_available()
    steps.append(("CUDA queried", memory()))
    torch.zeros(1, device="cuda")
    steps.append(("CUDA context", memory()))
    x = torch.zeros(TENSOR_MB * 2 ** 20 // 8, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    steps.append((f"{TENSOR_MB} MB tensor on the device", memory()))
    del x
    out = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
           "tensor_mb": TENSOR_MB, "steps": [{"step": name, **m} for name, m in steps]}
    m5._write(Path("outputs/q1_4/m5/c2/cuda_memory.json"), out)
    for st in out["steps"]:
        print(f"{st['step']:32s} private {st['private_mb']:5d} MB  working set {st['working_set_mb']:5d} MB  private working set {st['private_working_set_mb']:5d} MB")


if __name__ == "__main__":
    main()
