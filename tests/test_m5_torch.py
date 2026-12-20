"""The PyTorch pass of M5 (scripts/q1_4/m5_torch.py). The module must import without torch, which CI lacks. The
agreement tests in tests/m5_torch_cases.py need torch and run in a child process: importing a CUDA build of torch
commits about 0.9 GB of private memory on Windows, which would count against the peak-memory hard check that
later tests in this process assert."""
from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

from scripts.q1_4 import m5_torch

REPO = Path(__file__).resolve().parents[1]
TORCH = importlib.util.find_spec("torch") is not None


class Module(unittest.TestCase):
    def test_importing_the_module_never_imports_torch(self):
        tree = ast.parse(Path(m5_torch.__file__).read_text(encoding="utf-8"))
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [a.name for n in top for a in n.names] + [n.module for n in top if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any(name and name.split(".")[0] == "torch" for name in names), names)


@unittest.skipUnless(TORCH, "torch is not installed")
class TorchCases(unittest.TestCase):
    def test_every_torch_case_passes_in_a_child_process(self):
        r = subprocess.run([sys.executable, "-m", "unittest", "-v", "tests.m5_torch_cases"], cwd=REPO, env=os.environ.copy(),
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        probe = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.is_available())"], cwd=REPO,
                               env=os.environ.copy(), capture_output=True, text=True)
        if probe.stdout.strip() == "True":
            self.assertNotIn("CUDA unavailable", r.stderr, "with CUDA present the CUDA cases ran, not skipped")


if __name__ == "__main__":
    unittest.main()
