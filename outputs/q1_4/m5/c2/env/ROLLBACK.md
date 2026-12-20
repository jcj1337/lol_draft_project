# Rolling back the CUDA PyTorch install (checkpoint C2)

Installed on 2026-12-20 into the project's `.venv` only: the official wheel `torch-2.14.1+cu132-cp313-cp313-win_amd64.whl`
from `https://download.pytorch.org/whl/cu132` (SHA-256 `4d682f3fc2911a6d6538a340a23e2372ae539acae1b6b50f3299214021386860`),
with `--no-deps`, so no other package changed. System Python, the NVIDIA driver (617.42) and every other package are untouched.

The environment before the install is `pip_freeze_before.txt` beside this file. It had `torch==2.14.1+cpu`.

To return to the CPU build, from the project root:

    .venv\Scripts\python -m pip install --force-reinstall --no-deps "torch==2.14.1+cpu" --index-url https://download.pytorch.org/whl/cpu

The CPU wheel's SHA-256 on the index is `4eec5a4fadd7a18f9c75b97fdb374fbb579ce4b1604bf66eeb14dc2201d54def`. Then check
`.venv\Scripts\python -m pip freeze` against `pip_freeze_before.txt`; only the torch line should have differed.
