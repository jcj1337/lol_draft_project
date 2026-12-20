"""Checkpoint C2.1's targeted verification (docs/research/Q1.4_M5.md, checkpoint C2.1). Reads C2's stored fits and
recomputes nothing that the fit store keeps; nothing is written to the fit store.

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_c21 --part certificate|gpu|precision|efficiency|earlystop|eta|counters [--threads 6] [--root data/arrays]
                                  [--out outputs/q1_4]

    certificate  On the equivalence stage's 1M-game subsample: lowrank.certify of the stored H-C and H-F fits, then
                 H-F continued for C2's two rounds of at most 100 L-BFGS iterations from an empty memory, certified
                 after each, so the verdict's dependence on where L-BFGS stops can be read (C2.4).
    gpu          At C2.5's six points, the data gradient on the CPU, the CPU on the games in a keyed random order,
                 and the GPU on each order, judged by D-120's summation bound and norm criterion and by §9.4's old
                 per-component ratio; and the largest difference between the residuals sigmoid(eta) - y computed by
                 numpy and by torch on the device from the same logits, in units of u = 2^-53.
    precision    Synthetic planted worlds (Layout(1, 8)) of 3,000 to 192,000 games: H-C and H-F (k = 8, which cannot
                 bind) to the tight stop, certified, to see how the on-support deviation and its float64 floor grow
                 with the number of games while the decrements stay at rounding level. Reads no real data.
    efficiency   From C2's stored full-scale M5.1 trace: where D-064's 1e-9 rule would have stopped, and the
                 objective gap there. On the 1M subsample: M5.1 (k = 8) at kappa_F = 8 from the spectral start and
                 from the kappa_F = 1 solution, each to the tight stop, with the point where the 1e-9 rule would
                 have stopped read from the same deterministic trace, and H-C at kappa_tau =
                 1/8 cold from LR3 and warm from the kappa_tau = 1/4 fit. Iterations and seconds only: validation
                 losses are computed by m5.fit but are not reported, since this is not tuning.
    earlystop    D-064's adoption test for M5.1 at kappa_F = 8, k = 8 and 16, on the 1M subsample: the objective gap and
                 the validation-loss difference at the iteration where the 1e-9 rule would stop, against the final fit.
    eta          C21.10's estimates for checkpoint D from the measured records above and C2's; reads no data.
    counters     The watchdog's GPU sources (Windows' per-process dedicated and shared GPU memory, torch's reserved
                 and free device memory) against tensors of 64, 300 and 900 MB, below C2's 946 MB device peak.

Writes outputs/q1_4/m5/c21/<part>.json. Each part checks the machine's available physical memory first and stops
below the thresholds of D-121 (CPU 3,000 MB, GPU 5,000 MB).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_guard, m5_torch, tune
from src import dataset, logistic, lowrank, splits
from src.logistic import Layout
from src.splits import SUBSAMPLE_KEYS

ROUND = {"maxcor": 10, "ftol": 0.0, "gtol": 0.0, "maxiter": 100, "maxfun": 400}
ORDER_SEED = 20261220
KEYS = {"lr3": f"lr3_g{m5.FULL_GAMES}_LR3_S+0_L-1_X-1_A-1_tight", "hc": "M52_R+0_T-2_S+0_reference_tight",
        "hf": f"HF_k{m5.EQUIVALENCE_K}_R+0_T-2_S+0_spectral_tight", "m51": "bench_M51_k8_F+0_S+0_lbfgs_spectral_cpu",
        "full": "M51_k8_F+0_S+0_spectral_tight"}
PRECISION_GAMES = (3_000, 12_000, 48_000, 192_000)


def subsample(args):
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    s = m5.make_setup(data, reference, args.threads)
    return s, m5.subset(s, splits.subsample(data.rowid, np.ones(len(data.train.y), bool), m5.FULL_GAMES, SUBSAMPLE_KEYS[0]))


def stored(store: tune.Store, key: str, games_sha: str) -> np.ndarray:
    r = store.record(key)
    if r is None or r.get("games_sha", games_sha) != games_sha:
        raise SystemExit(f"{key} is missing or was fitted on other games; run scripts.q1_4.m5 --stages equivalence,bench")
    return store.theta(key)


def specs(sub):
    spec_c = m5.spec_for(sub, m5.check_config(m5.Config("M52", eR=0, eT=-2)))
    spec_f = lowrank.make_spec(sub.base.layout, "factorized", m5.EQUIVALENCE_K, sub.seen, spec_c.strength_lambda, spec_c.gamma, spec_c.mu)
    return spec_c, spec_f


def verdict(cert: dict) -> dict:
    return {"checks": m5.certificate_checks("fit", cert), "summary": m5.certificate_summary(cert)}


def part_certificate(args, store) -> dict:
    _, sub = subsample(args)
    spec_c, spec_f = specs(sub)
    phi_c, phi_f = stored(store, KEYS["hc"], sub.games_sha), stored(store, KEYS["hf"], sub.games_sha)
    pr_c, pr_f = m5.train_problem(sub, spec_c), m5.train_problem(sub, spec_f)
    out = {"games": len(sub.base.data.train.y), "hc": verdict(lowrank.certify(spec_c, phi_c, pr_c, args.threads)), "rounds": []}
    phi = phi_f
    data_pass = lowrank.cpu_pass(pr_f, args.threads)
    n = len(sub.base.data.train.y)
    for r in range(3):
        if r:
            trace = m5.Trace(spec_f, data_pass, n)
            phi, info = q14.lbfgs(trace, phi, lowrank.diagonal(spec_f, sub.base.column_counts, phi), options=ROUND)
        else:
            info = {"iterations": 0, "message": "stored fit"}
        cert = lowrank.certify(spec_f, phi, pr_f, args.threads)
        out["rounds"].append({"round": r, "iterations": info["iterations"], "message": info["message"], **verdict(cert)})
        last = out["rounds"][-1]["summary"]
        print(f"H-F round {r}: original certificate - 1 = {last['original']['certificate_max'] - 1:.2e}, on-support decrement/|F| "
              f"{last['stationarity']['decrement'] / abs(last['f']):.2e}, off {last['off_support']['decrement'] / abs(last['f']):.2e}, "
              f"gap/N {last['duality_gap']['gap_per_game']:.2e}", flush=True)
    return out


def part_gpu(args, store) -> dict:
    import torch
    _, sub = subsample(args)
    spec_c, spec_f = specs(sub)
    theta3 = stored(store, KEYS["lr3"], sub.games_sha)
    ref = m5.Reference(theta3, KEYS["lr3"], sub.games_sha)
    phi_c, phi_f = stored(store, KEYS["hc"], sub.games_sha), stored(store, KEYS["hf"], sub.games_sha)
    rng = np.random.default_rng(0)
    cases = {}
    for form, spec, phi0, phi in (("convex", spec_c, m5.spectral_start(spec_c, ref)[0], phi_c),
                                  ("factorized", spec_f, m5.spectral_start(spec_f, ref)[0], phi_f)):
        cases.update({f"{form} start": lowrank.theta(spec, phi0), f"{form} fitted": lowrank.theta(spec, phi),
                      f"{form} random": lowrank.theta(spec, phi + rng.normal(0.0, 1e-2, len(phi)))})
    problem = m5.train_problem(sub, spec_c)
    order = np.random.default_rng(ORDER_SEED).permutation(len(problem.y))
    shuffled = problem._replace(champ=problem.champ[order], patch=problem.patch[order], offset=problem.offset[order], y=problem.y[order])
    cpu, cpu_s = lowrank.cpu_pass(problem, args.threads), lowrank.cpu_pass(shuffled, args.threads)
    gpu, gpu_s = m5_torch.DevicePass(problem, "cuda"), m5_torch.DevicePass(shuffled, "cuda")
    m5_guard.Watchdog(m5_guard.GPU_POLICY).check_now("after the GPU passes were built")
    out = {"games": len(problem.y), "order_seed": ORDER_SEED, "points": {}, "residual_ulps": {}}
    for name, theta in cases.items():
        A, n = m5_torch.summation_scale(problem, theta, args.threads)
        res = {"cpu": cpu(theta), "cpu_shuffled": cpu_s(theta), "gpu": gpu(theta), "gpu_shuffled": gpu_s(theta), "gpu_repeat": gpu(theta)}
        pairs = (("gpu", "cpu"), ("cpu_shuffled", "cpu"), ("gpu_shuffled", "gpu"), ("gpu", "cpu_shuffled"))
        point = {}
        for a, b in pairs:
            (fa, ga), (fb, gb) = res[a], res[b]
            diff = np.abs(ga - gb)
            point[f"{a} vs {b}"] = {"f_relative": abs(fa - fb) / abs(fb),
                                    "old_ratio": float(np.max(diff / (m5.GPU_RELATIVE * np.abs(gb) + m5.GPU_ABSOLUTE))),
                                    "bound_ratio": m5_torch.bound_ratio(ga, gb, A, n),
                                    "norm_relative": float(np.linalg.norm(ga - gb) / np.linalg.norm(gb))}
        point["bit_identical"] = bool(res["gpu"][0] == res["gpu_repeat"][0] and np.array_equal(res["gpu"][1], res["gpu_repeat"][1]))
        out["points"][name] = point
        eta = logistic.logits(problem.layout, problem.blocks, theta, problem.champ, problem.patch, problem.offset, args.threads)
        r_cpu = np.exp(-np.logaddexp(0.0, -eta)) - problem.y
        et = torch.as_tensor(eta, device="cuda")
        r_gpu = (torch.exp(-torch.logaddexp(torch.zeros_like(et), -et)) - torch.as_tensor(problem.y, device="cuda")).cpu().numpy()
        out["residual_ulps"][name] = float(np.max(np.abs(r_gpu - r_cpu)) / m5_torch.UNIT_ROUNDOFF)
        print(name, json.dumps({k: v for k, v in point.items()}, default=float)[:400], flush=True)
    compared = {name: {"f_relative": p["gpu vs cpu"]["f_relative"], "bound_ratio": p["gpu vs cpu"]["bound_ratio"],
                       "norm_relative": p["gpu vs cpu"]["norm_relative"], "bit_identical": p["bit_identical"]}
                for name, p in out["points"].items()}
    out["checks"] = m5.gpu_checks(compared)
    out["cpu_self_checks"] = m5.gpu_checks({name: {"f_relative": p["cpu_shuffled vs cpu"]["f_relative"],
                                                   "bound_ratio": p["cpu_shuffled vs cpu"]["bound_ratio"],
                                                   "norm_relative": p["cpu_shuffled vs cpu"]["norm_relative"], "bit_identical": True}
                                            for name, p in out["points"].items()})
    out["device_peak_mb"] = gpu.peak_mb()
    return out


def part_precision(args, store) -> dict:
    from tests.test_lowrank import fit as tight_fit
    from tests.test_lowrank import planted, spectral_factors
    rng = np.random.default_rng(23)
    T = np.outer(rng.normal(0, 0.8, 8), rng.normal(0, 0.8, 8))
    T[2, 3] += 1.5
    out = {"worlds": []}
    for games in PRECISION_GAMES:
        t0 = time.time()
        problem, cc, seen = planted(Layout(1, 8), games, 23, {7: T})
        mu = np.full(25, 10.0)
        spec_c = lowrank.make_spec(problem.layout, "convex", 0, seen, 5.0, lowrank.threshold(seen, mu, 0.25) * mu, mu)
        pr = lowrank.data_problem(spec_c, problem)
        dp = lowrank.cpu_pass(pr, args.threads)
        zero = np.zeros(lowrank.size(spec_c))
        phi_c, res_c = tight_fit(spec_c, dp, zero, lowrank.diagonal(spec_c, cc, zero), 20000)
        spec_3 = spec_c._replace(gamma=np.full(25, 1e6))
        theta3, _ = tight_fit(spec_3, dp, zero, lowrank.diagonal(spec_3, cc, zero), 20000)
        spec_f = lowrank.make_spec(problem.layout, "factorized", 8, seen, 5.0, spec_c.gamma, spec_c.mu)
        moved = lowrank.move_main_effects(problem.layout, theta3, seen)
        phi0 = lowrank.pack(spec_f, moved[:problem.layout.strength_size], spectral_factors(spec_f, moved))
        phi_f, res_f = tight_fit(spec_f, dp, phi0, lowrank.diagonal(spec_f, cc, phi0), 40000)
        world = {"games": games, "hf_minus_hc_per_game": (res_f.fun - res_c.fun) / games,
                 "iterations": {"hc": int(res_c.nit), "hf": int(res_f.nit)}, "status": {"hc": int(res_c.status), "hf": int(res_f.status)}}
        for name, spec, phi in (("hc", spec_c, phi_c), ("hf", spec_f, phi_f)):
            c = lowrank.certify(spec, phi, pr, args.threads)
            world[name] = {"original_minus_1": c["original"]["certificate_max"] - 1, "max_deviation": c["stationarity"]["max_deviation"],
                           "deviation_over_floor": c["stationarity"]["max_deviation_over_floor"],
                           "on_decrement_relative": c["stationarity"]["decrement"] / abs(c["f"]),
                           "off_max": c["off_support"]["max"], "off_decrement_relative": c["off_support"]["decrement"] / abs(c["f"]),
                           "gap_per_game": c["duality_gap"]["gap_per_game"], "scaling_term_per_game": c["duality_gap"]["scaling_term"] / games,
                           "ranks": [g["rank"] for g in c["groups"]], "checks": [h["ok"] for h in m5.certificate_checks(name, c)]}
        world["seconds"] = round(time.time() - t0, 1)
        out["worlds"].append(world)
        print(json.dumps({k: world[k] for k in ("games", "hf_minus_hc_per_game", "iterations")}),
              {f: {k: f"{world[f][k]:.2e}" for k in ("original_minus_1", "max_deviation", "deviation_over_floor", "on_decrement_relative",
                                                     "gap_per_game")} for f in ("hc", "hf")}, flush=True)
    return out


def early_stop_point(trace: list, n: int, tol: float, window: int = tune.WINDOW) -> int | None:
    """The first iteration at which D-064's rule would trigger: F fell by less than tol per game over window iterations."""
    for i in range(window, len(trace)):
        if (trace[i - window][2] - trace[i][2]) / n < tol:
            return i
    return None


def part_efficiency(args, store) -> dict:
    full = store.record(KEYS["full"])
    n_full = full["games"]
    trace = full["trace"]
    stop = early_stop_point(trace, n_full, 1e-9)
    f_end = trace[-1][2]
    out = {"full_fit": {"iterations": full["iterations"], "seconds": full["seconds"], "early_stop_iteration": stop,
                        "early_stop_seconds": trace[stop][1] if stop is not None else None,
                        "gap_at_early_stop_per_game": (trace[stop][2] - f_end) / n_full if stop is not None else None,
                        "iterations_to": {f"{g:g}": next((i for i, p in enumerate(trace) if (p[2] - f_end) / n_full <= g), None)
                                          for g in (1e-6, 1e-8, 1e-9, 1e-10, 1e-12)}}}
    print("full fit:", out["full_fit"], flush=True)
    _, sub = subsample(args)
    n = len(sub.base.data.train.y)
    theta3 = stored(store, KEYS["lr3"], sub.games_sha)
    ref = m5.Reference(theta3, KEYS["lr3"], sub.games_sha)
    runs = {}

    def run(name, spec, cfg_key, start):
        phi, r = m5.fit(sub, spec, cfg_key, *start)
        stop = early_stop_point(r["trace"], n, 1e-9)
        runs[name] = {"iterations": r["iterations"], "passes": r["passes"], "seconds": r["seconds"], "f_per_game": r["f_per_game"],
                      "message": r["message"], "start": r["start_info"]["kind"], "early_stop_iteration": stop,
                      "early_stop_seconds": r["trace"][stop][1] if stop is not None else None,
                      "gap_at_early_stop_per_game": (r["trace"][stop][2] - r["f"]) / n if stop is not None else None,
                      "certificate_max": max(r["diagnostics"]["certificate"]), "ranks": r["diagnostics"]["ranks"]}
        print(name, {k: v for k, v in runs[name].items() if k != "ranks"}, flush=True)
        return phi, r

    cfg8 = m5.check_config(m5.Config("M51", k=8, eF=3))
    spec8 = m5.spec_for(sub, cfg8)
    run("m51_kF8_spectral_tight", spec8, m5.config_key(cfg8), m5.spectral_start(spec8, ref))
    phi1 = stored(store, KEYS["m51"], sub.games_sha)
    warm = (phi1, m5._start_info("warm_kF1", KEYS["m51"], phi1, sub.games_sha))
    run("m51_kF8_warm_from_kF1_tight", spec8, m5.config_key(cfg8), warm)
    cfgT = m5.check_config(m5.Config("M52", eT=-3))
    specT = m5.spec_for(sub, cfgT)
    run("hc_kT1/8_cold_from_lr3_tight", specT, m5.config_key(cfgT), m5.spectral_start(specT, ref))
    phi_c = stored(store, KEYS["hc"], sub.games_sha)
    run("hc_kT1/8_warm_from_kT1/4_tight", specT, m5.config_key(cfgT), (phi_c, m5._start_info("warm_kT1/4", KEYS["hc"], phi_c, sub.games_sha)))
    bench = store.record(KEYS["m51"])
    runs["m51_kF1_spectral_tight (C2 bench, stored)"] = {"iterations": bench["iterations"], "passes": bench["passes"], "seconds": bench["seconds"]}
    hc = store.record(KEYS["hc"])
    runs["hc_kT1/4_from_lr3_tight (C2, stored)"] = {"iterations": hc["iterations"], "passes": hc["passes"], "seconds": hc["seconds"]}
    out["subsample"] = {"games": n, "runs": runs}
    return out


def part_earlystop(args, store) -> dict:
    """D-064's adoption test for M5.1 at kappa_F = 8 (§7.4: validated again for each new family): on the 1M subsample,
    k = 8 and 16 from the spectral start to the tight stop with the validation loss scored at every iteration (clock
    stopped), and at the iteration where the 1e-9 rule triggers, (F - F*)/N <= 1e-8 and |val - val*| <= 1e-7."""
    _, sub = subsample(args)
    n = len(sub.base.data.train.y)
    ref = m5.Reference(stored(store, KEYS["lr3"], sub.games_sha), KEYS["lr3"], sub.games_sha)
    out = {"games": n, "rule": 1e-9, "criteria": {"gap": tune.TARGET_GAP, "validation": tune.TARGET_VALIDATION}, "fits": {}}
    for k in (8, 16):
        cfg = m5.check_config(m5.Config("M51", k=k, eF=3))
        spec = m5.spec_for(sub, cfg)
        phi0, _ = m5.spectral_start(spec, ref)
        trace = m5.Trace(spec, lowrank.cpu_pass(m5.train_problem(sub, spec), args.threads), n, lambda phi: m5.validate(sub, spec, phi))
        phi, info = q14.lbfgs(trace, phi0, lowrank.diagonal(spec, sub.base.column_counts, phi0))
        tr = [[p["passes"], p["seconds"], p["f"], p["grad_norm"]] for p in trace.trace]
        val = [p["validation"] for p in trace.trace]
        stop = early_stop_point(tr, n, 1e-9)
        gap = (tr[stop][2] - tr[-1][2]) / n
        dval = abs(val[stop] - val[-1])
        out["fits"][f"k{k}"] = {"iterations": info["iterations"], "seconds": tr[-1][1], "early_stop_iteration": stop,
                                "early_stop_seconds": tr[stop][1], "gap_per_game": gap, "validation_difference": dval,
                                "adopted": bool(gap <= tune.TARGET_GAP and dval <= tune.TARGET_VALIDATION),
                                "largest_validation_move_after_stop": float(max(abs(v - val[-1]) for v in val[stop:]))}
        print(f"k = {k}:", out["fits"][f"k{k}"], flush=True)
    return out


# Checkpoint D's fit counts (§7.3, D-117, §4.8, §9.9, D-105) and the scenario multipliers of C21.10.
D_COUNTS = {"m51": {"tuning": 16, "tight_refits": 3, "seed_spectral": 1, "seed_random": 3},
            "hc": {"tuning": 14, "tight_refits": 2},
            "hf": {"tuning": 5, "tight_refits": 1, "seed_spectral": 1, "seed_random": 3},
            "halves": {"m51": 2, "hc": 2, "hf": 2}}
SCENARIOS = {"optimistic": {"tight_scale": 0.8, "early_fraction": 0.25, "random_extra": 1.19, "pilot": 0.5, "eval": 1, "impl": 4, "report": 3},
             "realistic": {"tight_scale": 1.0, "early_fraction": 0.40, "random_extra": 1.35, "pilot": 1.0, "eval": 2, "impl": 6, "report": 5},
             "pessimistic": {"tight_scale": 1.7, "early_fraction": 1.0, "random_extra": 1.51, "pilot": 3.0, "eval": 5, "impl": 10, "report": 8}}


def part_eta(args, store) -> dict:
    """C21.10's estimates, from the measured records only (reads no data). Per-iteration cost at full scale: C2's full
    fit (seconds / iterations); H-C adds C2.6's SVD seconds per pass; the GPU multiplies the data pass by C2.7's
    full-scale ratio. Tight iterations at full scale: C2's 1,591 times the 1M ratio of kappa_F = 8 to kappa_F = 1 (M5.1,
    M5.2F) or the 1M ratio of full to 1M iterations times H-C's 1M count. Early-stopped tuning fits run early_fraction
    of a tight fit (measured 0.24 to 0.43; pessimistic: the rule is not adopted). Random starts take random_extra
    times the passes (C2.6: 1.19 to 1.51). Half-fold fits cost half per iteration."""
    full = store.record(KEYS["full"])
    eff = json.loads((args.out / "m5" / "c21" / "efficiency.json").read_text(encoding="utf-8"))
    runs = eff["subsample"]["runs"]
    c2 = json.loads((args.out / "m5" / "c2" / "m5.json").read_text(encoding="utf-8"))
    dev = {d: json.loads((args.out / "m5" / "c2" / f"device_{d}.json").read_text(encoding="utf-8")) for d in ("cpu", "cuda")}
    sec_it = full["seconds"] / full["iterations"]
    svd = c2["stages"]["bench"]["models"]["M52"]["runs"]["lbfgs_spectral_cpu"]["maps_seconds_per_pass"]
    data_pass = full["data_pass_seconds_per_pass"]
    gpu_ratio = dev["cuda"]["steady_median_seconds"] / dev["cpu"]["steady_median_seconds"]
    cost = {"cpu": {"factor": sec_it, "hc": sec_it + svd},
            "gpu": {"factor": sec_it - data_pass * (1 - gpu_ratio), "hc": sec_it - data_pass * (1 - gpu_ratio) + svd}}
    ratio_kf = runs["m51_kF8_spectral_tight"]["iterations"] / runs["m51_kF1_spectral_tight (C2 bench, stored)"]["iterations"]
    tight = {"factor": full["iterations"] * ratio_kf,
             "hc": full["iterations"] / runs["m51_kF1_spectral_tight (C2 bench, stored)"]["iterations"]
             * runs["hc_kT1/8_cold_from_lr3_tight"]["iterations"]}
    pilot_hours = 18 * 250 * runs["m51_kF8_spectral_tight"]["seconds"] / runs["m51_kF8_spectral_tight"]["iterations"] / 2 / 3600
    out = {"inputs": {"seconds_per_iteration_cpu": sec_it, "svd_seconds": svd, "data_pass_seconds": data_pass, "gpu_ratio": gpu_ratio,
                      "kappa_f8_iteration_ratio": ratio_kf, "tight_iterations": tight, "counts": D_COUNTS, "pilot_hours_base": pilot_hours},
           "scenarios": {}}
    for name, sc in SCENARIOS.items():
        row = {}
        for device in ("cpu", "gpu"):
            c = cost[device]
            t_f, t_h = tight["factor"] * sc["tight_scale"], tight["hc"] * sc["tight_scale"]
            m = D_COUNTS["m51"]
            m51 = c["factor"] * t_f * (m["tuning"] * sc["early_fraction"] + m["tight_refits"] + m["seed_spectral"] + m["seed_random"] * sc["random_extra"])
            h = D_COUNTS["hc"]
            hc = c["hc"] * t_h * (h["tuning"] * sc["early_fraction"] + h["tight_refits"])
            f = D_COUNTS["hf"]
            hf = c["factor"] * t_f * (f["tuning"] * sc["early_fraction"] + f["tight_refits"] + f["seed_spectral"] + f["seed_random"] * sc["random_extra"])
            hv = D_COUNTS["halves"]
            halves = 0.5 * (c["factor"] * t_f * (hv["m51"] + hv["hf"]) + c["hc"] * t_h * hv["hc"])
            pilot = pilot_hours * sc["pilot"] * (cost[device]["factor"] / cost["cpu"]["factor"])
            fits = {k: v / 3600 for k, v in (("m51", m51), ("hc", hc), ("hf", hf), ("halves", halves))}
            row[device] = {**fits, "pilot": pilot, "evaluation_m53": sc["eval"], "compute": sum(fits.values()) + pilot + sc["eval"],
                           "implementation": sc["impl"], "report": sc["report"]}
            row[device]["total"] = row[device]["compute"] + sc["impl"] + sc["report"]
        out["scenarios"][name] = row
        print(name, {d: {k: round(v, 1) for k, v in r.items()} for d, r in row.items()}, flush=True)
    return out


def part_counters(args, store) -> dict:
    """The watchdog's GPU sources against known allocations, below C2's measured device peak of 946 MB: Windows' per-process
    dedicated and shared GPU memory, torch's reserved memory, the device's free memory and the process's commit."""
    import torch
    out = {"before_cuda": {"gpu": m5_guard.gpu_process_memory(), "process": m5_guard.process_memory()}, "allocations": []}
    for mb in (64, 300, 900):
        x = torch.zeros(mb * 2 ** 17, dtype=torch.float64, device="cuda")
        torch.cuda.synchronize()
        time.sleep(1.5)
        out["allocations"].append({"tensor_mb": mb, "gpu": m5_guard.gpu_process_memory(), "reserved_mb": torch.cuda.memory_reserved() / 2 ** 20,
                                   "device_free_mb": m5_guard.device_free_mb(), "process": m5_guard.process_memory()})
        print(out["allocations"][-1], flush=True)
        del x
        torch.cuda.empty_cache()
    return out


PARTS = {"certificate": part_certificate, "gpu": part_gpu, "precision": part_precision, "efficiency": part_efficiency,
         "earlystop": part_earlystop, "eta": part_eta, "counters": part_counters}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=sorted(PARTS), required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args(argv)
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    policy = m5_guard.GPU_POLICY if args.part in ("gpu", "counters") else m5_guard.CPU_POLICY
    if args.part != "eta":
        m5_guard.preflight(policy)
    t0 = time.time()
    store = tune.Store(args.out / "m5" / "c2" / "fits")
    out = PARTS[args.part](args, store)
    out["seconds"] = round(time.time() - t0, 1)
    out["memory"] = m5_guard.process_memory()
    out["system"] = m5_guard.system_memory()
    path = args.out / "m5" / "c21" / f"{args.part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    m5._write(path, out)
    print(f"wrote {path} in {out['seconds']} s; memory {out['memory']}")


if __name__ == "__main__":
    main()
