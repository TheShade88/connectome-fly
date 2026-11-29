"""Generic multi-start greedy (1+1) search with interchangeable judges and proposal rules.

This is the algorithm of the earlier truss and jacket search scripts (their results are
`results/phase4b_greedy_ms_informed.csv` and `results/phase7_fly_jacket.csv`), factored out so the ablation can swap ONE component:

  problem   evaluates designs -> per-group utilisation, mass, feasibility (truss: numpy; jacket: CalculiX U1)
  proposals "guided": shrink one group with p ~ (1 - u_g) [0.55], resize step toward A*u/0.9 [0.20],
                      random +-1 / compound [0.25], grow the worst group if overstressed [p 0.8]
            "blind":  random +-1 on one group, or compound (+1 on a, -1 on b) [p 0.35]; no FEA information
  judge     ranks incumbent vs proposal from their group-utilisation vectors only (never mass):
            FlyJudgeArm (real fly pokes), SurrogateJudge (measured mean curve, optionally + measured noise),
            LinearJudge (sum of u with the same veto)
  rule      incumbent and proposal judged on a shared seed (rotates every 5 iterations); noisy judges
            re-judge near-ties (|delta| < race_hz) on a fresh seed and decide on the sum; accept on >=.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------------- problems
class TrussProblem:
    """16-member indeterminate truss, 4 groups, 8-entry catalogue, numpy solver (== CalculiX, scripts/truss_check_calculix.py)."""
    name, optimum = "truss", 96.9497           # kg, brute force

    def __init__(self):
        from ..fea import truss as T
        self.T, self.n_groups, self.n_cat = T, T.N_GROUPS, T.N_CAT

    def area(self, g, i):
        return float(self.T.CATALOG[i])

    def evaluate_many(self, designs, tag=""):
        out = []
        for d in designs:
            r = self.T.solve_idx(d)
            out.append({"group_util": self.T.group_util(r).tolist(), "mass": r.mass, "feasible": bool(r.feasible)})
        return out


class JacketProblem:
    """OC4-type jacket, 7 groups, CalculiX U1 (cached ledger `jacket_eval`)."""
    name, optimum = "jacket", 339249.0          # kg, best-known (resize loop + scipy DE)

    def __init__(self):
        from ..fea import jacket as JK, jacket_eval as EV
        self.JK, self.EV, self.n_groups, self.n_cat = JK, EV, JK.N_GROUPS, JK.N_CAT

    def area(self, g, i):
        return float(self.JK.tube_props(*self.JK.GROUP_CAT[g][i])[0])

    def evaluate_many(self, designs, tag=""):
        return self.EV.evaluate_many(designs, tag=tag)


# ----------------------------------------------------------------------------- proposals
def propose_blind(cur, n_groups, n_cat, rng, p_compound=0.35):
    while True:
        prop = list(cur)
        if rng.random() < p_compound:
            a, b = rng.choice(n_groups, size=2, replace=False); prop[a] += 1; prop[b] -= 1
        else:
            g = int(rng.integers(n_groups)); prop[g] += int(rng.choice([-1, 1]))
        if all(0 <= p < n_cat for p in prop):
            return prop


def propose_guided(cur, ug, problem, rng):
    ug = np.asarray(ug); G, C = problem.n_groups, problem.n_cat
    for _ in range(20):
        prop = list(cur); u = rng.random()
        if ug.max() > 1.0 and u < 0.8:
            g = int(np.argmax(ug)); prop[g] += 1
        elif u < 0.55:
            slack = (np.clip(1.0 - ug, 0.0, None) + 1e-3) * np.array([c > 0 for c in cur])
            if slack.sum() == 0:
                continue
            g = int(rng.choice(G, p=slack / slack.sum())); prop[g] -= 1
        elif u < 0.75:
            for g in range(G):
                target = problem.area(g, cur[g]) * ug[g] / 0.9
                want = int(np.argmin([abs(problem.area(g, i) - target) for i in range(C)]))
                prop[g] += int(np.sign(want - cur[g]))
        else:
            return propose_blind(cur, G, C, rng)
        if prop != list(cur) and all(0 <= x < C for x in prop):
            return prop
    return propose_blind(cur, G, C, rng)


# ----------------------------------------------------------------------------- taste mappings
def drives_truss_v31(ug):
    from ..brain.taste import sensory_map_group
    return [dict(zip(("sugar", "bitter"), sensory_map_group(float(u)))) for u in ug]


def drives_jacket_v5(ug):
    from ..brain.taste import drives_jacket_v5 as f
    return f(ug)


def drives_truss_v6_male(ug):
    """MaleCNS truss taste: sugar 70 + 50 u per group, v3.1 per-group bitter (docs/malecns.md)."""
    from ..brain.taste import BITTER_FLOOR, BITTER_GAIN, sugar_male
    out = []
    for u in ug:
        u = float(u); over = max(u - 1.0, 0.0)
        bitter = min(BITTER_FLOOR + BITTER_GAIN * over, 200.0) if over > 0 else 0.0
        out.append({"sugar": round(sugar_male(u) / 0.5) * 0.5, "bitter": round(bitter / 0.5) * 0.5})
    return out


def drives_jacket_v6_male(ug):
    """MaleCNS jacket taste: sugar 70 + 50 u per group, global bitter 200 Hz (docs/malecns.md)."""
    from ..brain.taste import drives_jacket_male as f
    return f(ug)


# ----------------------------------------------------------------------------- judges
# Measured fly response (MN9 right, Hz). Sugar: 5 seeds, logs/phase7_4_sugar_curve.txt (30-130 Hz) plus
# the response-surface sweep for 0/25 and 150-200 Hz. Bitter suppression at sugar 150 (same sweep).
SUGAR_X = np.array([0, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 150, 200.])
SUGAR_MEAN = np.array([0, 13, 36.6, 69.0, 89.4, 106.0, 112.6, 125.4, 130.4, 132.0, 138.8, 142.8, 145.6, 148.0, 160.])
SUGAR_STD = np.array([0, 6, 11.8, 7.2, 3.7, 6.0, 7.4, 4.8, 3.3, 5.1, 1.3, 4.9, 6.0, 4.2, 4.2])
BITTER_X = np.array([0, 25, 50, 75, 100, 125, 150, 175, 200.])
BITTER_MN9 = np.array([146, 140, 124, 113, 83, 44, 14, 0, 1.])


@dataclass(frozen=True)
class Curve:
    """A measured fly response: MN9 vs sugar (mean, per-poke std) and bitter suppression at sugar 150."""
    sx: np.ndarray
    smean: np.ndarray
    sstd: np.ndarray
    bx: np.ndarray
    bmn9: np.ndarray


FLYWIRE_CURVE = Curve(SUGAR_X, SUGAR_MEAN, SUGAR_STD, BITTER_X, BITTER_MN9)
# Male fly (MaleCNS, left MN9): sugar 40-200 Hz, 5 seeds; bitter 0-200 Hz at sugar 150, 3 seeds
# (scripts/malecns_taste_curves.py -> results/malecns_sugar_curve.csv, malecns_bitter_curve.csv).
MALE_CURVE = Curve(
    np.array([0, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200.]),
    np.array([0, 0.6, 2.2, 7.0, 9.4, 14.6, 23.4, 31.2, 46.2, 59.4, 67.0, 79.2, 92.6, 97.0, 105.6, 110.6, 112.0, 116.8]),
    np.array([0, 0.6, 0.8, 1.4, 0.9, 1.1, 4.0, 4.7, 4.8, 3.8, 4.8, 7.8, 4.2, 2.4, 6.9, 2.9, 3.5, 1.3]),
    np.array([0, 30, 60, 100, 150, 200.]),
    np.array([90.67, 21.33, 5.67, 0, 0, 0]))


def surrogate_mn9(sugar, bitter, c: Curve = FLYWIRE_CURVE):
    """Separable surrogate MN9(s, b) = mean_sugar(s) * supp(b), supp = MN9(150, b) / MN9(150, 0)."""
    return float(np.interp(sugar, c.sx, c.smean) * np.interp(bitter, c.bx, c.bmn9) / c.bmn9[0])


@dataclass
class SurrogateJudge:
    """A2 (noise=False) / A3 (noise=True). Noise: Gaussian with the measured per-poke std at that sugar,
    scaled by the bitter suppression, and DETERMINISTIC per (drive, seed) like the real fly's cache, so
    unchanged groups cancel exactly between incumbent and proposal on a shared seed."""
    drives: callable
    noise: bool = False
    curve: Curve = FLYWIRE_CURVE          # MALE_CURVE for the male-shaped judges M2 / M3
    deterministic: bool = field(init=False)

    def __post_init__(self):
        self.deterministic = not self.noise

    def _poke(self, d, seed):
        c = self.curve
        m = surrogate_mn9(d["sugar"], d["bitter"], c)
        if not self.noise:
            return m
        sd = np.interp(d["sugar"], c.sx, c.sstd) * np.interp(d["bitter"], c.bx, c.bmn9) / c.bmn9[0]
        h = int.from_bytes(hashlib.sha256(f"{d['sugar']:.1f}|{d['bitter']:.1f}|{seed}".encode()).digest()[:8], "little")
        return max(0.0, m + sd * np.random.default_rng(h).standard_normal())

    def scores(self, utils, seed, tags=None):
        return [sum(self._poke(d, seed) for d in self.drives(u)) for u in utils]


@dataclass
class LinearJudge:
    """A4: score = sum of u_g (no saturation, no fly), with the same veto (any u > 1 -> rejected)."""
    deterministic: bool = True

    def scores(self, utils, seed, tags=None):
        return [(-1.0 if max(u) > 1.0 else float(np.sum(u))) for u in utils]


@dataclass
class FlyJudgeArm:
    """A1: the real fly through FlyPool (cached, logged with seed)."""
    pool: object
    drives: callable
    deterministic: bool = False
    add_extra: bool = False               # score = MN9 + the pool's extra read-out neurons (male fly, premotor read-out)

    def scores(self, utils, seed, tags=None):
        jobs, spans = [], []
        for k, u in enumerate(utils):
            d = self.drives(u)
            spans.append((len(jobs), len(jobs) + len(d)))
            jobs += [(x, seed, (tags[k] if tags else "p8")) for x in d]
        res = self.pool.map(jobs)
        if self.add_extra:
            return [float(sum(r.rate + sum(r.extra) for r in res[a:b])) for a, b in spans]
        return [float(sum(r.rate for r in res[a:b])) for a, b in spans]   # MN9_R on FlyWire, MN9_L on MaleCNS


# ----------------------------------------------------------------------------- the search
def run(problem, judge, starts, iters, proposals="guided", seed_base=7000, rng_base=700, race_hz=11.0,
        tag="p8", log=print, seed_every=5):
    """Multi-start greedy. Returns (rows, finals). rows: one per (start, iteration)."""
    rngs = [np.random.default_rng(rng_base + k) for k in range(len(starts))]
    cur = [list(s) for s in starts]
    ev = {tuple(s): r for s, r in zip(starts, problem.evaluate_many(starts, tag=f"{tag}-start"))}
    rows = []
    for it in range(1, iters + 1):
        seed = seed_base + (it - 1) // seed_every
        props = [propose_guided(c, ev[tuple(c)]["group_util"], problem, r) if proposals == "guided"
                 else propose_blind(c, problem.n_groups, problem.n_cat, r) for c, r in zip(cur, rngs)]
        for p, r in zip(props, problem.evaluate_many(props, tag=tag)):
            ev[tuple(p)] = r
        ui = [ev[tuple(c)]["group_util"] for c in cur]; up = [ev[tuple(p)]["group_util"] for p in props]
        s_inc = judge.scores(ui, seed, [f"{tag}_s{k}_it{it}_inc" for k in range(len(cur))])
        s_prop = judge.scores(up, seed, [f"{tag}_s{k}_it{it}_prop" for k in range(len(cur))])
        delta = [p - i for p, i in zip(s_prop, s_inc)]
        raced = [False] * len(cur)
        if not judge.deterministic:
            race = [k for k, d in enumerate(delta) if abs(d) < race_hz]
            if race:
                r_i = judge.scores([ui[k] for k in race], seed + 10000, [f"{tag}_s{k}_it{it}_race_inc" for k in race])
                r_p = judge.scores([up[k] for k in race], seed + 10000, [f"{tag}_s{k}_it{it}_race_prop" for k in race])
                for j, k in enumerate(race):
                    s_inc[k] += r_i[j]; s_prop[k] += r_p[j]; delta[k] = s_prop[k] - s_inc[k]; raced[k] = True
        for k in range(len(cur)):
            acc = delta[k] >= 0
            if acc:
                cur[k] = props[k]
            r, pr = ev[tuple(cur[k])], ev[tuple(props[k])]
            rows.append({"start": k, "iter": it, "proposal": str(props[k]), "prop_feasible": pr["feasible"],
                         "accepted": acc, "raced": raced[k], "cur": str(cur[k]), "cur_mass": r["mass"],
                         "cur_feasible": r["feasible"]})
        if log and (it % 10 == 0 or it == iters):
            log(f"  it {it:3d}: " + " ".join(f"{ev[tuple(c)]['mass'] / (1e3 if problem.name == 'jacket' else 1):.0f}" for c in cur))
    finals = [(list(c), ev[tuple(c)]) for c in cur]
    return rows, finals


@dataclass
class ConstantJudge:
    """A5: the shuffled-connectome fly. Measured (scripts/shuffled_connectome.py, 3 shuffles x 3 seeds):
    MN9 = 0 Hz for every tested input (sugar 0-150 Hz, with or without bitter), so every design scores 0
    and the (1+1) rule accepts every proposal: a random walk with no veto."""
    deterministic: bool = True

    def scores(self, utils, seed, tags=None):
        return [0.0 for _ in utils]
