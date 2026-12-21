"""The PyTorch side of M6 (docs/research/Q1.4_M6.md §3 and §5): the networks of src/transformer.py on a device, their
training loop with checkpoints, and the meter that enforces a GPU time budget.

fit() minimizes the mean log loss of sigmoid(offset + f(draft)) with AdamW. All games live on the device, so an epoch is a
permutation and index lookups there. A fit's state is its parameters, the optimizer's state, the step and the history.
The order of an epoch's games depends only on the seed and the epoch, so a resumed fit takes the same steps as an
uninterrupted one. There is no early stopping: a fit runs its schedule and its last step is the result.

Matrix products of the attention layers may run in bfloat16. The final normalization, the readout, the sum over slots and the
loss never do, because a draft effect of 0.01 log-odds would lose half its digits otherwise.

Importing this module never imports torch; every function that needs it imports it.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from scripts.q1_4 import m5_guard
from src import transformer
from src.transformer import RELATION, ROLES, SIGN, SLOTS, Spec

PRECISIONS = ("fp32", "tf32", "bf16")
BETAS, WARMUP, CLIP = (0.9, 0.999), 0.05, 1.0
EVAL_BATCH = 1 << 14
SAVE_SECONDS, HEARTBEAT_SECONDS = 60.0, 5.0
REPLACE_TRIES = 40


class BudgetSpent(m5_guard.Interrupt):
    """The GPU time budget is used up."""


def replace(tmp: Path, path: Path) -> None:
    """os.replace, tried again while another process, such as OneDrive, has the file open, which Windows refuses."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05)


class Schedule(NamedTuple):
    """How a fit is trained. epochs x (games // batch) steps, a linear warmup, then a cosine to zero."""
    lr: float = 1e-3
    epochs: int = 6
    batch: int = 8192
    weight_decay: float = 0.1
    seed: int = 1
    precision: str = "bf16"


class Games(NamedTuple):
    """Device tensors, one row per game: champion codes (n, 10) uint8, patch codes, the fixed log-odds and blue's win."""
    champ: object
    patch: object
    offset: object
    y: object


def setup(device: str) -> None:
    """Deterministic kernels, so a repeated fit gives the same bits on the same device. Call before the first CUDA use. The mode also
    fills new memory by default, which nothing here reads before writing and which costs 10% of a step."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was asked for and is not available")


def games(champ, patch, offset, y, device: str) -> Games:
    import torch

    def put(a, dtype):
        return torch.as_tensor(np.ascontiguousarray(a, dtype=dtype)).to(device)
    return Games(put(champ, np.uint8), put(patch, np.int64), put(offset, np.float32), put(y, np.float32))


def tensors(params: dict, device: str, grad: bool = True) -> dict:
    import torch
    return {k: torch.tensor(v, dtype=torch.float32, device=device, requires_grad=grad) for k, v in params.items()}


class Network:
    """f(d) of src/transformer.forward for one spec on a device."""

    def __init__(self, spec: Spec, device: str, precision: str = "fp32"):
        import torch
        if precision not in PRECISIONS:
            raise ValueError(f"unknown precision {precision!r}; expected one of {PRECISIONS}")
        self.spec, self.device, self.precision = transformer.check(spec), device, precision
        self.role = torch.arange(SLOTS, device=device) % ROLES
        self.relation = torch.as_tensor(RELATION, device=device)
        self.sign = torch.as_tensor(SIGN, device=device)
        self.others = 1 - torch.eye(SLOTS, device=device)

    def __call__(self, p: dict, champ, patch, precision: str | None = None):
        import torch
        import torch.nn.functional as F
        s, K, precision = self.spec, self.spec.champions, precision or self.precision
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        c = champ.long()
        with torch.autocast(self.device, torch.bfloat16, enabled=precision == "bf16"):
            x = (F.embedding(c, p["champion"]) + p["role"][self.role] + F.embedding(self.role * K + c, p["role_champion"])
                 + F.embedding(patch[:, None] * K + c, p["patch_champion"]))
            if s.mixer == "attention":
                n, width = len(c), s.dim // s.heads
                for layer in range(s.layers):
                    q = {k: p[f"{layer}.{k}"] for k in ("norm1", "shift1", "qkv", "bias", "merge", "norm2", "shift2", "up", "up_shift", "down")}
                    h = (F.layer_norm(x, (s.dim,), q["norm1"], q["shift1"], transformer.EPS) @ q["qkv"]).view(n, SLOTS, 3, s.heads, width)
                    h = h.permute(2, 0, 3, 1, 4)
                    # Written out: torch's fused attention kernel takes 62% of a step here and is slower on ten tokens.
                    a = h[0] @ h[1].transpose(-1, -2) / width ** 0.5 + F.embedding(self.relation, q["bias"].T).permute(2, 0, 1)
                    mixed = torch.softmax(a, -1) @ h[2]
                    x = x + mixed.transpose(1, 2).reshape(n, SLOTS, s.dim) @ q["merge"]
                    z = F.layer_norm(x, (s.dim,), q["norm2"], q["shift2"], transformer.EPS) @ q["up"] + q["up_shift"]
                    x = x + F.gelu(z, approximate="tanh") @ q["down"]
        with torch.autocast(self.device, enabled=False):
            x = F.layer_norm(x.float(), (s.dim,), p["norm"], p["shift"], transformer.EPS)
            u = x @ p["readout"]
            if s.mixer == "pairs":
                rho = F.embedding(self.relation, p["rho"]) * self.others[:, :, None]
                u = u + ((x @ p["left"]) * torch.einsum("ijk,njk->nik", rho, x @ p["right"])).sum(-1)
            return u @ self.sign


def nll(z, y):
    """Per-game log loss of log-odds z."""
    import torch.nn.functional as F
    return F.binary_cross_entropy_with_logits(z, y, reduction="none")


def predict(net: Network, p: dict, g: Games) -> np.ndarray:
    """(n,) float32 f, always computed in fp32, the precision a served model has."""
    import torch
    with torch.no_grad():
        return torch.cat([net(p, g.champ[i:i + EVAL_BATCH], g.patch[i:i + EVAL_BATCH], "fp32") for i in range(0, len(g.y), EVAL_BATCH)]).cpu().numpy()


def learning_rate(s: Schedule, step: int, steps: int) -> float:
    warm = max(1, round(WARMUP * steps))
    return s.lr * ((step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))


def optimizer(p: dict, s: Schedule, device: str):
    import torch
    return torch.optim.AdamW([{"params": [v for k, v in p.items() if transformer.decayed(k)], "weight_decay": s.weight_decay},
                              {"params": [v for k, v in p.items() if not transformer.decayed(k)], "weight_decay": 0.0}],
                             lr=s.lr, betas=BETAS, fused=device == "cuda")


def train_step(net: Network, p: dict, opt, g: Games, rows, lr: float) -> tuple:
    """One AdamW step on the games in rows. Returns the batch's loss before the step, its loss without f, and the gradient's
    norm before clipping, as device tensors."""
    import torch
    for group in opt.param_groups:
        group["lr"] = lr
    offset, y = g.offset[rows], g.y[rows]
    loss = nll(offset + net(p, g.champ[rows], g.patch[rows]), y).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([v for v in p.values() if v.grad is not None], CLIP)
    opt.step()
    return loss.detach(), nll(offset, y).mean(), norm.detach()


def epoch_order(n: int, s: Schedule, epoch: int, device: str):
    import torch
    return torch.randperm(n, generator=torch.Generator(device).manual_seed(1_000_003 * s.seed + epoch), device=device)


def save(path: Path, state: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    replace(tmp, path)


def fit(spec: Spec, s: Schedule, train: Games, validation: Games, device: str, poll: Callable[[], None] = lambda: None,
        checkpoint: Path | None = None, fingerprint: str = "", evaluations: int = 4) -> tuple[dict, list[dict], dict]:
    """(parameters as numpy arrays, history, run). poll() is called before every step and may raise m5_guard.Interrupt. The
    fit then saves its state to checkpoint and lets the exception through, and the same call later resumes from it. Ctrl+C can fall
    inside a step, so it leaves the last periodic checkpoint. A checkpoint with another fingerprint is ignored. history has one row per evaluation, with the gain over the offset alone,
    in nats, on the batches since the last row and on the validation games."""
    import torch
    n = len(train.y)
    per_epoch = n // s.batch
    steps = s.epochs * per_epoch
    if steps == 0:
        raise ValueError(f"{n} games hold no batch of {s.batch}")
    marks = {round((i + 1) * steps / evaluations) for i in range(evaluations)} | {steps}
    net = Network(spec, device, s.precision)
    p = tensors(transformer.init(spec, s.seed), device)
    opt = optimizer(p, s, device)
    step, history, seconds, resumed = 0, [], 0.0, 0
    sums = torch.zeros(3, device=device)
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["fingerprint"] == fingerprint:
            with torch.no_grad():
                for k, v in p.items():
                    v.copy_(state["params"][k])
            opt.load_state_dict(state["optimizer"])
            step, history, seconds, resumed, sums = state["step"], state["history"], state["seconds"], state["resumed"] + 1, state["sums"].to(device)
    y = validation.y.cpu().numpy()
    offset = validation.offset.cpu().numpy()
    base = np.logaddexp(0, np.where(y == 1, -offset, offset).astype(np.float64)).mean()
    began = last_save = time.perf_counter()

    def store() -> None:
        if checkpoint is not None:
            save(checkpoint, {"params": {k: v.detach() for k, v in p.items()}, "optimizer": opt.state_dict(), "step": step, "history": history, "sums": sums,
                              "seconds": seconds + time.perf_counter() - began, "resumed": resumed, "fingerprint": fingerprint})
    order, order_epoch, since = None, -1, history[-1]["step"] if history else 0
    try:
        while step < steps:
            poll()
            epoch, k = divmod(step, per_epoch)
            if epoch != order_epoch:
                order, order_epoch = epoch_order(n, s, epoch, device), epoch
            sums += torch.stack(train_step(net, p, opt, train, order[k * s.batch:(k + 1) * s.batch], learning_rate(s, step, steps)))
            step += 1
            if step in marks:
                loss, reference, norm = (sums / (step - since)).tolist()
                if not math.isfinite(loss):
                    raise FloatingPointError(f"the training loss is {loss} at step {step}")
                f = predict(net, p, validation).astype(np.float64)
                z = offset + f
                history.append({"step": step, "epoch": step / per_epoch, "train_gain": reference - loss, "gradient_norm": norm,
                                "validation_gain": float(base - np.logaddexp(0, np.where(y == 1, -z, z)).mean()), "rms_f": float(np.sqrt(np.mean(f * f)))})
                since = step
                sums.zero_()
            if time.perf_counter() - last_save > SAVE_SECONDS:
                store()
                last_save = time.perf_counter()
    except m5_guard.Interrupt:
        store()
        raise
    seconds += time.perf_counter() - began
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)
    return ({k: v.detach().cpu().numpy() for k, v in p.items()}, history,
            {"steps": steps, "games_seen": steps * s.batch, "seconds": seconds, "resumed": resumed, "parameters": sum(v.numel() for v in p.values())})


class Meter:
    """A GPU time budget kept on disk, so it holds across processes. Time runs from entering the context, which must happen
    before the first CUDA call, to leaving it, whatever the GPU does in between. A process that dies is charged up to its last
    heartbeat plus one interval."""

    def __init__(self, path: Path, limit_seconds: float, what: str, clock=time.perf_counter):
        self.path, self.limit, self.what, self.clock = Path(path), float(limit_seconds), what, clock
        self.began = self.beat = None

    def sessions(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))["sessions"] if self.path.exists() else []

    def used(self) -> float:
        running = 0.0 if self.began is None else self.clock() - self.began
        return running + sum(s["seconds"] for i, s in enumerate(self.sessions()) if self.began is None or i != self.index)

    def _write(self, closed: bool) -> None:
        rows = self.sessions()
        seconds = self.clock() - self.began + (0 if closed else HEARTBEAT_SECONDS)
        row = {"what": self.what, "started": self.started, "seconds": round(seconds, 1), "closed": closed}
        rows[self.index:] = [row]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"limit_seconds": self.limit, "used_seconds": round(sum(r["seconds"] for r in rows), 1), "sessions": rows}, indent=1),
                       encoding="utf-8")
        replace(tmp, self.path)
        self.beat = self.clock()

    def __enter__(self) -> "Meter":
        if self.used() >= self.limit:
            raise BudgetSpent(f"the GPU budget of {self.limit:.0f} s is spent")
        self.index, self.started, self.began = len(self.sessions()), time.strftime("%Y-%m-%dT%H:%M:%S"), self.clock()
        self.deadline = self.began + self.limit - sum(s["seconds"] for s in self.sessions())
        self._write(False)
        return self

    def check(self) -> None:
        """Raises BudgetSpent once the budget is used up."""
        if self.clock() - self.beat > HEARTBEAT_SECONDS:
            self._write(False)
        if self.clock() >= self.deadline:
            raise BudgetSpent(f"the GPU budget of {self.limit:.0f} s is spent")

    def __exit__(self, *_) -> None:
        self._write(True)
        self.began = None
