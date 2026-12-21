"""The PyTorch data pass of M5 and the CUDA compatibility check (docs/research/Q1.4_M5.md §9.3 and §9.4).

    python -m scripts.q1_4.m5_torch --check [--device cuda]

DevicePass computes F and its gradient on theta for one Problem on a torch device, with the same
contract as src/logistic.loss_grad, so a low-rank objective (src/lowrank.objective) takes either pass and
scipy's L-BFGS-B stays on the host. The champion codes, patches, offsets, outcomes and the penalty go to
the device once. Each chunk of games is encoded on the device by src/logistic.py's rules: a strength term
at column (5 p + r) K + c, a lane term at K min(c_i, c_j) + max(c_i, c_j) with sign sign(c_j - c_i), a
pair term at K c_i + c_j with its term's sign, each table's slice start added. A game's terms are summed
in term order from the first term, as the CPU pass sums them, then the offset is added, so a game's
log-odds has the CPU pass's bits. Sums over games run in a different order, so F and the gradient agree
with the CPU pass only to rounding (§9.4: 1e-12 relative for F, 1e-10 relative plus 1e-14 absolute per
gradient component). float64 throughout.

Importing this module never imports torch; every function that needs it imports it.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src.logistic import GROUPS, ROLES, TERM_BLOCK, TERM_GROUP, TERM_I, TERM_J, TERM_LANE, TERM_SIGN, Problem


def available(device: str) -> bool:
    """Whether torch imports and can run on device: always for "cpu", only with CUDA for "cuda"."""
    try:
        import torch
    except ImportError:
        return False
    return device == "cpu" or (device.startswith("cuda") and torch.cuda.is_available())


def versions() -> dict:
    """torch's version, the CUDA version it was built for and the name of CUDA device 0, which a GPU result
    depends on."""
    import torch
    return {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_device": torch.cuda.get_device_name(0)}


class DevicePass:
    """theta -> (F, gradient on theta) for problem on a torch device.

    Scatters use index_add_ under torch.use_deterministic_algorithms(True), set here for the process.
    Checkpoint C2 must confirm that two passes on the GPU give bit-identical results; if index_add_ is not
    deterministic there, the fallback is a torch.sort of each table's column indices, computed once,
    followed by segment_reduce.

    timing accumulates, over calls, the seconds spent moving theta to the device, computing, and moving F
    and the gradient back, each measured after a device synchronization."""

    def __init__(self, problem: Problem, device: str = "cuda", chunk: int = 1 << 20):
        import torch
        torch.use_deterministic_algorithms(True)
        self.torch, self.device, self.chunk = torch, torch.device(device), chunk
        self.layout, self.penalty = problem.layout, np.asarray(problem.penalty, dtype=np.float64)
        self.terms = np.flatnonzero(np.isin(TERM_BLOCK, list(problem.blocks)))
        self.starts = {g: problem.layout.group_slice(g).start for g in range(len(GROUPS))}

        def put(a, dtype):
            return torch.as_tensor(np.ascontiguousarray(a)).to(device=self.device, dtype=dtype)

        self.champ = put(problem.champ, torch.int64)
        self.patch = put(problem.patch, torch.int64)
        self.offset = put(problem.offset, torch.float64)
        self.y = put(problem.y, torch.float64)
        self.timing = {"calls": 0, "upload": 0.0, "compute": 0.0, "download": 0.0}

    def with_penalty(self, penalty) -> "DevicePass":
        """This pass with another penalty vector, sharing the games already on the device, so that fits of
        different specs on one setup hold one copy of the games there; timing restarts."""
        import copy
        other = copy.copy(self)
        other.penalty = np.asarray(penalty, dtype=np.float64)
        other.timing = {"calls": 0, "upload": 0.0, "compute": 0.0, "download": 0.0}
        return other

    def _sync(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def peak_mb(self) -> float | None:
        """The peak memory torch has allocated on this pass's CUDA device, in MB; None off CUDA."""
        if self.device.type != "cuda":
            return None
        return self.torch.cuda.max_memory_allocated(self.device) / 2 ** 20

    def _columns(self, c, p):
        """(column, sign) of each active term for a chunk with codes c (n, 10) and patches p (n,), in term
        order. sign is a float or an (n,) tensor for a lane term."""
        K = self.layout.champions
        for t in self.terms:
            i, j, g = int(TERM_I[t]), int(TERM_J[t]), int(TERM_GROUP[t])
            if g < 0:
                yield (p * ROLES + i % ROLES) * K + c[:, i], float(TERM_SIGN[t])
            elif TERM_LANE[t]:
                lo, hi = self.torch.minimum(c[:, i], c[:, j]), self.torch.maximum(c[:, i], c[:, j])
                yield self.starts[g] + K * lo + hi, self.torch.sign(c[:, j] - c[:, i]).to(self.torch.float64)
            else:
                yield self.starts[g] + K * c[:, i] + c[:, j], float(TERM_SIGN[t])

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        torch = self.torch
        t0 = time.perf_counter()
        th = torch.as_tensor(np.ascontiguousarray(theta, dtype=np.float64)).to(self.device)
        self._sync()
        t1 = time.perf_counter()
        grad = torch.zeros_like(th)
        loss = torch.zeros((), dtype=torch.float64, device=self.device)
        for start in range(0, len(self.y), self.chunk):
            c, p = self.champ[start:start + self.chunk], self.patch[start:start + self.chunk]
            acc = None
            for col, sign in self._columns(c, p):
                term = th[col] * sign
                acc = term if acc is None else acc + term
            eta = self.offset[start:start + self.chunk] + acc
            y = self.y[start:start + self.chunk]
            zero = torch.zeros_like(eta)
            loss += torch.logaddexp(zero, torch.where(y == 1, -eta, eta)).sum()
            r = torch.exp(-torch.logaddexp(zero, -eta)) - y
            for col, sign in self._columns(c, p):
                grad.index_add_(0, col, r * sign)
        self._sync()
        t2 = time.perf_counter()
        g, f = grad.cpu().numpy(), float(loss.item())
        t3 = time.perf_counter()
        for name, seconds in (("upload", t1 - t0), ("compute", t2 - t1), ("download", t3 - t2)):
            self.timing[name] += seconds
        self.timing["calls"] += 1
        theta = np.asarray(theta, dtype=np.float64)
        return f + 0.5 * float(np.sum(self.penalty * theta * theta)), g + self.penalty * theta


UNIT_ROUNDOFF = 2.0 ** -53
RESIDUAL_ULPS = 64


def summation_scale(problem: Problem, theta: np.ndarray, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Per column j of theta, A_j = sum_i |r_i| |z_ij| and n_j = sum_i |z_ij|, over the games of problem at theta,
    r_i = sigmoid(eta_i) - y_i. g_j - lambda_j theta_j is the sum of the n_j terms r_i z_ij, so A_j is the scale of
    its rounding error, which a tolerance relative to |g_j| ignores where the terms cancel (Q1.4_M5, C21.3)."""
    from src import logistic as lg
    pr = problem
    segments = lg._segments(pr.layout, pr.blocks)

    def chunk(part):
        cols, signs = lg._encode(pr.layout, pr.champ[part], pr.patch[part], pr.blocks)
        eta = pr.offset[part] + lg._dot(theta, cols, signs, segments)
        absr = np.abs(lg._sigmoid(eta) - pr.y[part])
        unit = [np.abs(s) if isinstance(s, np.ndarray) else abs(float(s)) for s in signs]
        return lg._scatter(cols, unit, absr, segments), lg._scatter(cols, unit, np.ones_like(absr), segments)

    A, n = np.zeros(pr.layout.size), np.zeros(pr.layout.size)
    for _, (a, c) in lg._map(chunk, len(pr.y), threads):
        lg._add(A, segments, a)
        lg._add(n, segments, c)
    return A, n


def gradient_bound(A: np.ndarray, n: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The largest difference two float64 evaluations of the same gradient can show per component, whatever order
    each sums its terms in: 2 gamma_{n_j} A_j for the two sums (Higham, Accuracy and Stability of Numerical
    Algorithms, 2002, eq. 4.4: |fl(sum x) - sum x| <= gamma_{n-1} sum |x| for any order), RESIDUAL_ULPS u n_j for
    residuals computed by two exp/log1p implementations from the same logits, and 2 u |g_j| for adding the penalty
    term. gamma_n = n u / (1 - n u)."""
    nu = n * UNIT_ROUNDOFF
    return 2 * nu / (1 - nu) * A + RESIDUAL_ULPS * UNIT_ROUNDOFF * n + 2 * UNIT_ROUNDOFF * np.abs(g)


def bound_ratio(g_a: np.ndarray, g_b: np.ndarray, A: np.ndarray, n: np.ndarray) -> float:
    """The largest |g_a - g_b| / gradient_bound over components; a component whose bound is 0 (a cell no game
    touches, with no penalty term) must agree exactly, else the ratio is infinite."""
    diff, bound = np.abs(g_a - g_b), gradient_bound(A, n, g_b)
    ratio = np.divide(diff, bound, out=np.where(diff > 0, np.inf, 0.0), where=bound > 0)
    return float(ratio.max())


def check(device: str = "cuda") -> dict:
    """What checkpoint C needs to know before using the GPU: versions, CUDA availability, the device and
    its architectures, and the process's peak private memory before and after CUDA starts."""
    import scipy

    from scripts.p0.build import peak_memory_mb
    out = {"numpy": np.__version__, "scipy": scipy.__version__, "device": device}
    try:
        import torch
    except ImportError as e:
        return {**out, "torch": None, "error": str(e)}
    out.update({"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                "peak_private_mb_before_cuda": peak_memory_mb().get("peak_private_mb")})
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.zeros(1, device=device)
        arch = torch.cuda.get_arch_list()
        free, total = torch.cuda.mem_get_info(device)
        out.update({"device_name": torch.cuda.get_device_name(device), "capability": torch.cuda.get_device_capability(device),
                    "arch_list": arch, "sm_86": "sm_86" in arch, "vram_free_mb": round(free / 2 ** 20),
                    "vram_total_mb": round(total / 2 ** 20), "peak_private_mb_after_cuda": peak_memory_mb().get("peak_private_mb")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    print(json.dumps(check(args.device), indent=1))


if __name__ == "__main__":
    main()
