"""Tests of the M5.3 residual-analysis functions (scripts/q1_4/m5_residuals.py) on small synthetic tables.
Expected values come from hand arithmetic or from the definitions, never from the function under test."""
from __future__ import annotations

import json
import unittest

import numpy as np

from scripts.q1_4 import m5_residuals as m5r
from src.logistic import GROUPS

K = 8
G = len(GROUPS)
LANES = tuple(g for g, (a, b, _) in enumerate(GROUPS) if a == b)
LANE = LANES[0]
CROSS = GROUPS.index((0, 1, True))
ALLY = GROUPS.index((0, 1, False))
NAMES = [f"c{i}" for i in range(K)]
PLAIN = (dict, list, str, int, float, bool, type(None))


def zeros() -> np.ndarray:
    return np.zeros((G, K, K))


def put(T: np.ndarray, g: int, x: int, y: int, v: float) -> None:
    """Set one cell; a lane cell also sets its mirror to -v (n uses put_n)."""
    T[g, x, y] = v
    if g in LANES:
        T[g, y, x] = -v


def put_n(n: np.ndarray, g: int, x: int, y: int, games: float) -> None:
    n[g, x, y] = games
    if g in LANES:
        n[g, y, x] = games


def tables(rng) -> np.ndarray:
    """A residual set: standard normal cells, lanes antisymmetric."""
    T = rng.standard_normal((G, K, K))
    for g in LANES:
        U = np.triu(T[g], 1)
        T[g] = U - U.T
    return T


def counts(rng, hi: int = 5000) -> np.ndarray:
    n = rng.integers(0, hi, (G, K, K)).astype(float)
    for g in LANES:
        U = np.triu(n[g], 1)
        n[g] = U + U.T
    return n


def cells_of(q, g) -> list:
    rows, cols = q[g]
    return list(zip(rows.tolist(), cols.tolist()))


def numbers(x, path=""):
    """Every number in a JSON-plain tree, keyed by its path, for comparing two outputs."""
    if isinstance(x, dict):
        return {k: v for key, val in x.items() for k, v in numbers(val, f"{path}/{key}").items()}
    if isinstance(x, list):
        return {k: v for i, val in enumerate(x) for k, v in numbers(val, f"{path}/{i}").items()}
    return {path: x}


class Selection(unittest.TestCase):
    def test_qualifying_keeps_lane_pairs_once_and_filters_by_games(self):
        n = zeros()
        put_n(n, LANE, 1, 4, 1500)
        put_n(n, LANE, 2, 3, 999)
        n[CROSS, 4, 1], n[CROSS, 1, 4], n[CROSS, 2, 2] = 1000, 5000, 999
        q = m5r.qualifying(n, 1000)
        self.assertEqual(cells_of(q, LANE), [(1, 4)])
        self.assertEqual(cells_of(q, CROSS), [(1, 4), (4, 1)])
        self.assertEqual(sum(len(q[g][0]) for g in range(G)), 3)

    def test_top_cells_lists_a_lane_pair_once_by_its_sign_at_x_below_y(self):
        R, n, se = zeros(), np.full((G, K, K), 2000.0), np.full((G, K, K), 0.5)
        put(R, LANE, 2, 5, 0.4)
        put(R, LANE, 6, 1, 0.3)
        out = m5r.top_cells(R, n, se, NAMES)[LANE]
        self.assertEqual(out["positive"], [{"g": LANE, "x": 2, "y": 5, "row": "c2", "col": "c5", "games": 2000,
                                            "value": 0.4, "se": 0.5, "z": 0.8}])
        self.assertEqual(out["negative"], [{"g": LANE, "x": 1, "y": 6, "row": "c1", "col": "c6", "games": 2000,
                                            "value": -0.3, "se": 0.5, "z": -0.6}])

    def test_top_cells_orders_by_value_caps_at_top_and_filters_thin_cells(self):
        R, n, se = zeros(), np.full((G, K, K), 2000.0), np.ones((G, K, K))
        for x, y, v in ((0, 1, 0.5), (2, 3, 0.9), (3, 0, 0.6), (6, 7, -0.2), (1, 0, -0.8), (5, 5, -0.1)):
            R[CROSS, x, y] = v
        R[CROSS, 4, 5], n[CROSS, 4, 5] = 0.95, 999
        out = m5r.top_cells(R, n, se, NAMES, top=2)[CROSS]
        self.assertEqual([(e["x"], e["y"], e["value"]) for e in out["positive"]], [(2, 3, 0.9), (3, 0, 0.6)])
        self.assertEqual([(e["x"], e["y"], e["value"]) for e in out["negative"]], [(1, 0, -0.8), (6, 7, -0.2)])


class Funnel(unittest.TestCase):
    def test_bins_count_lane_pairs_once_with_median_and_p90(self):
        R, n = zeros(), zeros()
        put(R, LANE, 3, 6, 0.2)
        put_n(n, LANE, 3, 6, 50)
        for i, (x, y) in enumerate([(x, y) for x in range(K) for y in range(K)][:10]):
            R[CROSS, x, y], n[CROSS, x, y] = (i + 1) * (-1) ** i, 500
        R[CROSS, 7, 7], n[CROSS, 7, 7] = 0.05, 20000
        R[CROSS, 7, 6], n[CROSS, 7, 6] = -3.0, 5
        out = m5r.funnel(R, n)
        lane, cross = out["groups"][LANE], out["groups"][CROSS]
        self.assertEqual([b["cells"] for b in lane], [0, 1, 0, 0, 0])
        self.assertAlmostEqual(lane[1]["median_abs"], 0.2)
        self.assertIsNone(lane[0]["median_abs"])
        self.assertEqual([b["cells"] for b in cross], [1, 0, 10, 0, 1])
        self.assertAlmostEqual(cross[0]["median_abs"], 3.0)
        self.assertAlmostEqual(cross[2]["median_abs"], 5.5)
        self.assertAlmostEqual(cross[2]["p90_abs"], 9.1)
        self.assertAlmostEqual(cross[4]["p90_abs"], 0.05)
        self.assertEqual([b["cells"] for b in out["pooled"]], [1, 1, 10, 0, 1])
        self.assertEqual([(b["lo"], b["hi"]) for b in out["pooled"]],
                         [(1.0, 10.0), (10.0, 100.0), (100.0, 1000.0), (1000.0, 10000.0), (10000.0, None)])


class Distributions(unittest.TestCase):
    def test_weighted_sd_and_kurtosis_match_hand_computation(self):
        R, L, n = zeros(), zeros(), zeros()
        for (x, y), r, l, w in zip([(0, 1), (2, 3), (4, 5)], [1, 2, 4], [0, 0, 3], [1000, 1000, 2000]):
            R[CROSS, x, y], L[CROSS, x, y], n[CROSS, x, y] = r, l, w
        put(R, LANE, 1, 4, 0.3)
        put_n(n, LANE, 1, 4, 100)
        put(R, LANE, 2, 3, -0.2)
        put_n(n, LANE, 2, 3, 300)
        out = m5r.distributions(R, L, n)
        cross = out[CROSS]
        self.assertEqual((cross["cells"], cross["games"]), (3, 4000))
        self.assertAlmostEqual(cross["sd_R"], np.sqrt(1.6875))
        self.assertAlmostEqual(cross["sd_L"], 1.5)
        self.assertAlmostEqual(cross["excess_kurtosis_R"], 3.64453125 / 1.6875 ** 2 - 3)
        lane = out[LANE]
        self.assertEqual((lane["cells"], lane["games"]), (2, 400))
        self.assertAlmostEqual(lane["sd_R"], np.sqrt(0.0525), msg="a lane's moments are about 0")
        self.assertAlmostEqual(lane["excess_kurtosis_R"], 0.003225 / 0.0525 ** 2 - 3)
        self.assertEqual(out[ALLY], {"cells": 0, "games": 0, "sd_R": None, "sd_L": None, "excess_kurtosis_R": None})


class Comparisons(unittest.TestCase):
    def test_identical_variants_correlate_1_and_sign_flipped_minus_1(self):
        rng = np.random.default_rng(1)
        R, n = tables(rng), counts(rng)
        thin = np.argwhere(n[CROSS] < 1000)[0]
        same = R.copy()
        same[CROSS, thin[0], thin[1]] = 100.0
        out = m5r.stability({"a": R, "b": same, "c": -R}, n, top=5)
        self.assertEqual(sorted(out), ["a|b", "a|c", "b|c"])
        for g in range(G):
            self.assertAlmostEqual(out["a|b"]["groups"][g]["corr"], 1.0)
            self.assertEqual(out["a|b"]["groups"][g]["jaccard"], 1.0)
            self.assertAlmostEqual(out["a|c"]["groups"][g]["corr"], -1.0)
            self.assertEqual(out["a|c"]["groups"][g]["jaccard"], 1.0)
        self.assertAlmostEqual(out["a|b"]["median_corr"], 1.0)
        self.assertAlmostEqual(out["a|c"]["median_corr"], -1.0)
        self.assertEqual(out["a|c"]["median_jaccard"], 1.0)

    def test_agreement_spearman_is_pearson_of_average_ranks_with_ties(self):
        A, B, n, ones = zeros(), zeros(), zeros(), np.ones((G, K, K))
        for (x, y), a, b in zip([(0, 1), (0, 2), (1, 3), (2, 5), (4, 6)], [1, 2, 2, 3, 5], [2, 1, 4, 4, 3]):
            A[CROSS, x, y], B[CROSS, x, y], n[CROSS, x, y] = a, b, 1000
        got = m5r.agreement({"a": A, "b": B}, {"a": ones, "b": ones}, n, top=2)["a|b"]["groups"][CROSS]
        self.assertEqual(got["cells"], 5)
        self.assertAlmostEqual(got["spearman"], 3.75 / 9.5)
        self.assertAlmostEqual(got["corr_z"], 2.6 / np.sqrt(9.2 * 6.8))
        self.assertAlmostEqual(got["jaccard_z"], 1 / 3)

    def test_agreement_compares_z_not_raw_values(self):
        rng = np.random.default_rng(2)
        R, n = tables(rng), counts(rng)
        se = 1 / np.sqrt(n / 4 + 1)
        out = m5r.agreement({"a": R, "b": 2 * R, "c": -R}, {"a": se, "b": 2 * se, "c": se}, n, top=5)
        for g in range(G):
            self.assertAlmostEqual(out["a|b"]["groups"][g]["corr_z"], 1.0)
            self.assertAlmostEqual(out["a|b"]["groups"][g]["spearman"], 1.0)
            self.assertEqual(out["a|b"]["groups"][g]["jaccard_z"], 1.0)
            self.assertAlmostEqual(out["a|c"]["groups"][g]["corr_z"], -1.0)
            self.assertAlmostEqual(out["a|c"]["groups"][g]["spearman"], -1.0)

    def test_statistics_do_not_depend_on_champion_code_order(self):
        rng = np.random.default_rng(3)
        R, L, n = tables(rng), tables(rng), counts(rng)
        se = 1 / np.sqrt(n / 4 + 1)
        p = rng.permutation(K)

        def run(R, L, n, se):
            return {"dist": m5r.distributions(R, L, n), "stab": m5r.stability({"R": R, "L": L}, n, top=5),
                    "agree": m5r.agreement({"R": R, "L": L}, {"R": se, "L": 2 * se}, n, top=5),
                    "repl": m5r.replication(R, L, n, top=5)}

        base = numbers(run(R, L, n, se))
        moved = numbers(run(*(T[:, p][:, :, p] for T in (R, L, n, se))))
        self.assertEqual(base.keys(), moved.keys())
        for key, v in base.items():
            if v is None:
                self.assertIsNone(moved[key], key)
            else:
                self.assertAlmostEqual(moved[key], v, msg=key)

    def test_subspace_cos2_is_1_for_identical_and_0_for_orthogonal_subspaces(self):
        rng = np.random.default_rng(4)
        Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
        P, _ = np.linalg.qr(rng.standard_normal((K, K)))
        La = Q[:, :2] @ np.diag([3.0, 1.0]) @ P[:, :2].T
        Lb = Q[:, 2:4] @ np.diag([2.0, 1.0]) @ P[:, 2:4].T
        Lc = Q[:, [0, 2]] @ np.diag([2.0, 1.0]) @ P[:, [0, 2]].T
        same = m5r.subspace_cos2(La, 5 * La, 2, False)
        self.assertAlmostEqual(same["left"], 1.0)
        self.assertAlmostEqual(same["right"], 1.0)
        orth = m5r.subspace_cos2(La, Lb, 2, False)
        self.assertAlmostEqual(orth["left"], 0.0)
        self.assertAlmostEqual(orth["right"], 0.0)
        self.assertAlmostEqual(m5r.subspace_cos2(La, Lc, 2, False)["mean"], 0.5)
        A = np.outer(Q[:, 0], Q[:, 1]) - np.outer(Q[:, 1], Q[:, 0])
        B = np.outer(Q[:, 2], Q[:, 3]) - np.outer(Q[:, 3], Q[:, 2])
        self.assertAlmostEqual(m5r.subspace_cos2(A, 2 * A, 2, True)["mean"], 1.0)
        self.assertAlmostEqual(m5r.subspace_cos2(A, B, 2, True)["mean"], 0.0)
        with self.assertRaises(ValueError):
            m5r.subspace_cos2(A, B, 1, True)


class Replication(unittest.TestCase):
    def test_slope_recovers_planted_shrinkage_and_is_1_for_identical_halves(self):
        rng = np.random.default_rng(5)
        Ra, n = tables(rng), np.full((G, K, K), 2000.0)
        Rb = 0.5 * Ra + 1e-6 * tables(rng)
        out = m5r.replication(Ra, Rb, n, top=10)
        for part in out["groups"] + [out["pooled"]]:
            self.assertEqual(part["selected"], 10)
            self.assertAlmostEqual(part["a_to_b"]["slope"], 0.5, places=4)
            self.assertAlmostEqual(part["a_to_b"]["slope_origin"], 0.5, places=4)
            self.assertAlmostEqual(part["a_to_b"]["median_ratio"], 0.5, places=4)
            self.assertEqual(part["a_to_b"]["sign_agreement"], 1.0)
            self.assertAlmostEqual(part["b_to_a"]["slope"], 2.0, places=3)
            self.assertAlmostEqual(part["average"]["slope"], 1.25, places=3)
        same = m5r.replication(Ra, Ra, n, top=10)
        for part in same["groups"] + [same["pooled"]]:
            self.assertAlmostEqual(part["average"]["slope"], 1.0)
            self.assertEqual(part["jaccard"], 1.0)

    def test_each_direction_selects_on_its_own_half(self):
        rng = np.random.default_rng(6)
        Ra, n = zeros(), zeros()
        spots = [(x, y) for x in range(K) for y in range(K)]
        for (x, y), size in zip([spots[i] for i in rng.permutation(len(spots))[:30]], range(1, 31)):
            Ra[CROSS, x, y], n[CROSS, x, y] = size * rng.choice([-1, 1]), 1000
        Rb = np.where(np.abs(Ra) > 20, 0.5, 2.0) * Ra
        out = m5r.replication(Ra, Rb, n, top=10)
        for part in (out["groups"][CROSS], out["pooled"]):
            self.assertEqual((part["cells"], part["selected"]), (30, 10))
            self.assertAlmostEqual(part["a_to_b"]["slope"], 0.5, msg="A's top 10 are the cells with |R_a| > 20")
            self.assertAlmostEqual(part["b_to_a"]["slope"], 0.5, msg="B's top 10 are the cells with 10 < |R_a| <= 20")
            self.assertEqual(part["jaccard"], 0.0)
        self.assertEqual(out["groups"][ALLY]["a_to_b"]["slope"], None)


class Cells(unittest.TestCase):
    def test_shared_specific_reports_beta_share_and_lane_orientation(self):
        L, R = zeros(), zeros()
        L[CROSS, 1, 2], R[CROSS, 1, 2] = 0.3, -0.1
        put(L, LANE, 2, 5, 0.2)
        put(R, LANE, 2, 5, 0.6)
        cross, lane, empty = m5r.shared_specific(L, R, [(CROSS, 1, 2), (LANE, 5, 2), (ALLY, 0, 3)])
        self.assertAlmostEqual(cross["beta"], 0.2)
        self.assertAlmostEqual(cross["share"], 0.25)
        self.assertEqual((lane["x"], lane["y"]), (2, 5))
        self.assertAlmostEqual(lane["L"], 0.2)
        self.assertAlmostEqual(lane["R"], 0.6)
        self.assertAlmostEqual(lane["share"], 0.75)
        self.assertEqual((empty["beta"], empty["share"]), (0.0, None))

    def test_examples_rank_by_abs_z_and_flip_lane_orientation(self):
        R, n, se = zeros(), np.full((G, K, K), 2000.0), np.ones((G, K, K))
        R[CROSS, 1, 3], R[CROSS, 2, 4], R[CROSS, 0, 5] = 10.0, -6.0, 1.0
        n[CROSS, 0, 5] = 10
        put(R, LANE, 2, 5, 0.7)
        put(R, LANE, 1, 3, 0.9)
        se[LANE, 2, 5] = se[LANE, 5, 2] = 0.5
        HA, HB = zeros(), zeros()
        put(HA, LANE, 2, 5, 0.3)
        put(HB, LANE, 2, 5, -0.1)
        cells = [{"label": "big", "g": CROSS, "x": 1, "y": 3}, {"label": "second", "g": CROSS, "x": 2, "y": 4},
                 {"label": "lane", "g": LANE, "x": 5, "y": 2}, {"label": "thin", "g": CROSS, "x": 0, "y": 5}]
        big, second, lane, thin = m5r.examples({"d": R}, {"d": se}, n, cells, NAMES, halves={"d": (HA, HB)}, top=1)
        self.assertEqual((big["defs"]["d"]["rank"], big["defs"]["d"]["in_top"], big["defs"]["d"]["z"]), (1, True, 10.0))
        self.assertEqual((second["defs"]["d"]["rank"], second["defs"]["d"]["in_top"]), (2, False))
        self.assertEqual((lane["x"], lane["y"], lane["row"], lane["col"], lane["flipped"]), (2, 5, "c2", "c5", True))
        d = lane["defs"]["d"]
        self.assertEqual((d["value"], d["z"], d["rank"]), (0.7, 1.4, 1), "rank follows |z| = 1.4 over the 0.9 pair's 0.9")
        self.assertEqual((d["half_a"], d["half_a_same_sign"], d["half_b"], d["half_b_same_sign"]), (0.3, True, -0.1, False))
        self.assertEqual((thin["qualifies"], thin["games"], thin["defs"]["d"]["rank"], thin["defs"]["d"]["in_top"]),
                         (False, 10, None, False))

    def test_discordant_finds_sign_and_strength_disagreements_and_ignores_agreement(self):
        defs = {k: zeros() for k in ("d1", "d2", "d3")}
        se = {k: np.ones((G, K, K)) for k in defs}
        n = np.full((G, K, K), 2000.0)
        planted = [(CROSS, 0, 1, (4.0, -0.5, 2.0)), (CROSS, 2, 3, (5.0, 0.5, 0.2)), (CROSS, 4, 5, (4.0, 3.5, 2.0)),
                   (ALLY, 1, 2, (-3.5, 3.2, 0.0)), (CROSS, 6, 7, (9.0, -9.0, 0.0)), (LANE, 1, 4, (6.0, 6.0, 6.0)),
                   (LANE, 6, 2, (7.0, 0.0, 0.0)), (CROSS, 3, 4, (2.5, -2.5, 0.0))]
        for g, x, y, zs in planted:
            for k, z in zip(defs, zs):
                put(defs[k], g, x, y, z)
        n[CROSS, 6, 7] = 500
        out = m5r.discordant(defs, se, n, NAMES)
        self.assertEqual([(e["g"], e["x"], e["y"], e["strong"], e["strong_z"]) for e in out],
                         [(LANE, 2, 6, "d1", -7.0), (CROSS, 2, 3, "d1", 5.0), (CROSS, 0, 1, "d1", 4.0), (ALLY, 1, 2, "d1", -3.5)])
        lane, weak, sign, both = out
        self.assertEqual((weak["opposite_sign"], weak["weak_elsewhere"]), (False, True))
        self.assertEqual((sign["opposite_sign"], sign["weak_elsewhere"]), (True, False))
        self.assertEqual(both["z"], {"d1": -3.5, "d2": 3.2, "d3": 0.0})
        self.assertEqual(lane["z"], {"d1": -7.0, "d2": 0.0, "d3": 0.0})
        with self.assertRaises(ValueError):
            m5r.discordant({"d1": defs["d1"]}, se, n, NAMES)

    def test_disagreements_rank_opposite_signs_by_smaller_magnitude(self):
        L, R, n = zeros(), zeros(), np.full((G, K, K), 2000.0)
        for g, x, y, l, r in ((CROSS, 0, 1, 0.5, -0.2), (CROSS, 2, 3, -0.1, 0.9), (ALLY, 1, 1, 0.4, 0.4),
                              (ALLY, 2, 2, 0.0, -0.6), (LANE, 5, 1, -0.3, 0.3), (CROSS, 4, 5, 1.0, -1.0)):
            put(L, g, x, y, l)
            put(R, g, x, y, r)
        n[CROSS, 4, 5] = 10
        out = m5r.disagreements(L, R, n, NAMES)
        self.assertEqual([(e["g"], e["x"], e["y"], e["L"], e["R"]) for e in out],
                         [(LANE, 1, 5, 0.3, -0.3), (CROSS, 0, 1, 0.5, -0.2), (CROSS, 2, 3, -0.1, 0.9)])
        self.assertEqual(len(m5r.disagreements(L, R, n, NAMES, top=2)), 2)


class PlainJson(unittest.TestCase):
    def assert_plain(self, x, path="out"):
        self.assertIn(type(x), PLAIN, path)
        if isinstance(x, dict):
            for k, v in x.items():
                self.assertIs(type(k), str, path)
                self.assert_plain(v, f"{path}/{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                self.assert_plain(v, f"{path}/{i}")

    def outputs(self, min_games):
        rng = np.random.default_rng(7)
        R, L, Rb, n = tables(rng), tables(rng), tables(rng), counts(rng)
        se = 1 / np.sqrt(n / 4 + 1)
        names = np.array(NAMES)
        cells = [{"label": "a", "g": CROSS, "x": 1, "y": 2}, {"label": "b", "g": LANE, "x": 4, "y": 0}]
        defs, ses = {"R": R, "L": L}, {"R": se, "L": se}
        return {"top": m5r.top_cells(R, n, se, names, min_games),
                "shared": m5r.shared_specific(L, R, [(CROSS, 1, 2), (LANE, 4, 0)]),
                "dist": m5r.distributions(R, L, n, min_games), "stab": m5r.stability(defs, n, min_games),
                "sub": m5r.subspace_cos2(L[LANE], R[LANE], 2, True), "funnel": m5r.funnel(R, n * (min_games < 1e9)),
                "dis": m5r.disagreements(L, R, n, names, min_games), "repl": m5r.replication(R, Rb, n, min_games),
                "agree": m5r.agreement(defs, ses, n, min_games),
                "ex": m5r.examples(defs, ses, n, cells, names, halves={"R": (R, Rb)}, min_games=min_games),
                "disc": m5r.discordant(defs, ses, n, names, min_games, z_strong=1.0)}

    def test_outputs_are_plain_json(self):
        out = self.outputs(1000)
        self.assert_plain(out)
        json.dumps(out, allow_nan=False)
        self.assertTrue(out["disc"] and out["dis"] and out["top"][CROSS]["positive"])

    def test_empty_selections_give_none(self):
        out = self.outputs(1e9)
        self.assert_plain(out)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["top"][CROSS], {"positive": [], "negative": []})
        self.assertEqual((out["dis"], out["disc"]), ([], []))
        self.assertEqual(out["dist"][CROSS]["sd_R"], None)
        self.assertEqual((out["stab"]["R|L"]["median_corr"], out["stab"]["R|L"]["median_jaccard"]), (None, None))
        self.assertEqual(out["agree"]["R|L"]["groups"][LANE]["spearman"], None)
        self.assertEqual((out["repl"]["pooled"]["selected"], out["repl"]["pooled"]["a_to_b"]["slope"],
                          out["repl"]["pooled"]["jaccard"]), (0, None, None))
        self.assertEqual(out["funnel"]["pooled"][0]["median_abs"], None)
        self.assertEqual(out["ex"][0]["defs"]["R"]["rank"], None)


if __name__ == "__main__":
    unittest.main()
