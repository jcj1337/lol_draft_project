"""M6's draft networks (docs/research/Q1.4_M6.md §3): their specification, their parameters and a numpy forward pass. The
torch pass that trains them is scripts/q1_4/m6_torch.py. This module never imports torch, so CI and an engine can use it.

A network maps ten champion codes in slot order (blue top to support, then red) and a patch to a draft effect in log-odds:

    f(d) = sum over blue slots of u_i - sum over red slots of u_i

u_i is one number per slot, computed by the same weights for every slot. A slot knows its own champion and role, the patch,
and for every other slot the two roles and whether they share a team. Nothing says which team is blue, so swapping the teams
permutes the u_i and negates f exactly in real arithmetic.

Two mixers compute u_i from the same tokens x_i = champion + role + (role, champion) + (patch, champion):

    attention   pre-norm transformer layers. A logit between slots i and j is q_i . k_j / sqrt(head width) + bias[head, relation(i, j)].
                Every u_i can depend on all ten champions.
    pairs       u_i = w . x_i + sum over j != i of sum_k (A x_i)_k rho[relation(i, j), k] (C x_j)_k. Its effects stop at pairs of
                champions, so it is the control that separates better pair estimates from effects beyond pairs.

The readouts w and rho start at zero, so an untrained network adds nothing to the model it corrects.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

ROLES, SLOTS = 5, 10
MIXERS = ("attention", "pairs")
TEAM = np.repeat([0, 1], ROLES)
SIGN = np.repeat([1.0, -1.0], ROLES).astype(np.float32)
RELATIONS = 2 * ROLES * ROLES
RELATION = (TEAM[:, None] != TEAM[None]) * ROLES * ROLES + (np.arange(SLOTS) % ROLES)[:, None] * ROLES + np.arange(SLOTS) % ROLES
TOKEN_STD, TEAM_BIAS, EPS = 0.1, 1.0, 1e-5


class Spec(NamedTuple):
    champions: int = 173
    patches: int = 5
    mixer: str = "attention"
    dim: int = 64
    layers: int = 2
    heads: int = 4
    ffn: int = 128


def check(spec: Spec) -> Spec:
    if spec.mixer not in MIXERS:
        raise ValueError(f"unknown mixer {spec.mixer!r}; expected one of {MIXERS}")
    if spec.mixer == "attention" and (spec.dim % spec.heads or spec.heads % 2):
        raise ValueError(f"{spec.heads} heads must be even and divide the width {spec.dim}")
    return spec


def init(spec: Spec, seed: int) -> dict[str, np.ndarray]:
    """Float32 parameters by name. The (role, champion) and (patch, champion) tables start at zero, so a rarely seen
    combination starts at its champion's own vector. Half the heads start leaning to allies and half to enemies."""
    check(spec)
    rng = np.random.default_rng(seed)
    d, f = spec.dim, spec.ffn

    def normal(shape, std):
        return rng.normal(0.0, std, shape).astype(np.float32)

    p = {"champion": normal((spec.champions, d), TOKEN_STD), "role": normal((ROLES, d), TOKEN_STD),
         "role_champion": np.zeros((ROLES * spec.champions, d), np.float32), "patch_champion": np.zeros((spec.patches * spec.champions, d), np.float32)}
    if spec.mixer == "attention":
        lean = TEAM_BIAS * np.where(np.arange(RELATIONS) < ROLES * ROLES, 1.0, -1.0) * np.where(np.arange(spec.heads) % 2 == 0, 1.0, -1.0)[:, None]
        for layer in range(spec.layers):
            out = d ** -0.5 / np.sqrt(2 * spec.layers)
            p.update({f"{layer}.norm1": np.ones(d, np.float32), f"{layer}.shift1": np.zeros(d, np.float32), f"{layer}.qkv": normal((d, 3 * d), d ** -0.5),
                      f"{layer}.bias": lean.astype(np.float32), f"{layer}.merge": normal((d, d), out), f"{layer}.norm2": np.ones(d, np.float32),
                      f"{layer}.shift2": np.zeros(d, np.float32), f"{layer}.up": normal((d, f), d ** -0.5), f"{layer}.up_shift": np.zeros(f, np.float32),
                      f"{layer}.down": normal((f, d), out * (d / f) ** 0.5)})
    else:
        p.update({"left": normal((d, f), d ** -0.5), "right": normal((d, f), d ** -0.5), "rho": np.zeros((RELATIONS, f), np.float32)})
    return {**p, "norm": np.ones(d, np.float32), "shift": np.zeros(d, np.float32), "readout": np.zeros(d, np.float32)}


def decayed(name: str) -> bool:
    """Whether weight decay applies: to every table and matrix, not to norms, shifts and attention biases."""
    return not any(name.rpartition(".")[2].startswith(k) for k in ("norm", "shift", "bias", "up_shift"))


def size(params: dict) -> int:
    return sum(int(a.size) for a in params.values())


def _norm(x: np.ndarray, scale: np.ndarray, shift: np.ndarray) -> np.ndarray:
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * scale + shift


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi, dtype=np.float32) * (x + 0.044715 * x * x * x)))


def forward(spec: Spec, p: dict, champ: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """(n,) f for champion codes champ (n, 10) and patch codes patch (n,), in the parameters' precision."""
    c, t = np.asarray(champ, dtype=np.intp), np.asarray(patch, dtype=np.intp)[:, None]
    role, K, n = np.arange(SLOTS) % ROLES, spec.champions, len(c)
    x = p["champion"][c] + p["role"][role] + p["role_champion"][role * K + c] + p["patch_champion"][t * K + c]
    if spec.mixer == "attention":
        width = spec.dim // spec.heads
        for layer in range(spec.layers):
            q = {k: p[f"{layer}.{k}"] for k in ("norm1", "shift1", "qkv", "bias", "merge", "norm2", "shift2", "up", "up_shift", "down")}
            h = (_norm(x, q["norm1"], q["shift1"]) @ q["qkv"]).reshape(n, SLOTS, 3, spec.heads, width).transpose(2, 0, 3, 1, 4)
            a = h[0] @ h[1].swapaxes(-1, -2) / np.sqrt(width, dtype=x.dtype) + q["bias"][:, RELATION]
            a = np.exp(a - a.max(-1, keepdims=True))
            mixed = (a / a.sum(-1, keepdims=True) @ h[2]).transpose(0, 2, 1, 3).reshape(n, SLOTS, spec.dim)
            x = x + mixed @ q["merge"]
            x = x + _gelu(_norm(x, q["norm2"], q["shift2"]) @ q["up"] + q["up_shift"]) @ q["down"]
        u = _norm(x, p["norm"], p["shift"]) @ p["readout"]
    else:
        x = _norm(x, p["norm"], p["shift"])
        rho = p["rho"][RELATION] * (1 - np.eye(SLOTS, dtype=x.dtype))[:, :, None]
        u = x @ p["readout"] + ((x @ p["left"]) * np.einsum("ijk,njk->nik", rho, x @ p["right"])).sum(-1)
    return u @ SIGN.astype(u.dtype)
