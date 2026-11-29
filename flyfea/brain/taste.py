"""The sensory mapping: truss result -> (sugar Hz, bitter Hz) -> MN9 rate.

Chosen from the response-surface sweep (results/phase2_sweep.csv) so the signal lands where the circuit has
resolution (sugar 40-125 Hz is the steep part of the MN9 curve; bitter needs
~60 Hz to move MN9 clearly beyond the +-4 Hz trial noise, and 150 Hz collapses it).

sugar  = 40 + 85 * max utilisation         (how hard the governing member works)
bitter = 1500 * max overstress             (worst constraint violation, scaled hard)

v1 used MEAN utilisation for sugar; its catalog steps were ~1.5 Hz of sugar,
below the ~10 Hz the fly can resolve. MAX
utilisation gives ~10-25 Hz per step, and fully-stressed design = governing
member at allowable, which is exactly what it measures.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..fea import truss as T
from .fly import FlyJudge

SUGAR_BASE, SUGAR_GAIN = 40.0, 85.0
BITTER_GAIN = 1500.0
BITTER_FLOOR = 60.0   # v3.1: any overstress at all tastes at least this bitter (~-25 Hz MN9)


def sensory_map(res: T.TrussResult) -> tuple[float, float]:
    sugar = SUGAR_BASE + SUGAR_GAIN * min(res.util_max, 1.0)
    bitter = BITTER_GAIN * res.overstress
    return sugar, min(bitter, 200.0)


@dataclass
class Evaluation:
    idx: list[int]
    sugar_hz: float
    bitter_hz: float
    mn9_hz: float
    mass: float
    util_mean: float
    util_max: float
    seed: int
    wall_s: float


def fly_score(fly: FlyJudge, idx, trials: int = 1, seed: int | None = None, tag: str = "") -> Evaluation:
    res = T.solve_idx(idx)
    sugar, bitter = sensory_map(res)
    r = fly.poke(sugar, bitter, trials=trials, seed=seed, tag=tag)
    return Evaluation([int(i) for i in idx], sugar, bitter, r.rate, res.mass, res.util_mean, res.util_max,
                      r.seed, r.wall_s)


# --- v3: the fly tastes every member group ------------------------------------
def sensory_map_group(util_g: float, quant: float = 0.5) -> tuple[float, float]:
    """Per-group (sugar, bitter), quantised to `quant` Hz so unchanged groups hit the cache.

    v3.1: bitter has a floor. A strength check is pass/fail, so *any* overstress
    must outweigh the sugar gained by touching the limit (run 2 of v3.0 accepted
    a 1.5 % overstress -- 23 Hz bitter vs +24 Hz sugar -- and was trapped).
    """
    sugar = SUGAR_BASE + SUGAR_GAIN * min(util_g, 1.0)
    over = max(util_g - 1.0, 0.0)
    bitter = min(BITTER_FLOOR + BITTER_GAIN * over, 200.0) if over > 0 else 0.0
    return round(sugar / quant) * quant, round(bitter / quant) * quant


@dataclass
class GroupEvaluation:
    idx: list[int]
    util_g: list[float]
    sugar_g: list[float]
    bitter_g: list[float]
    mn9_g: list[float]
    seed: int
    mass: float
    util_max: float

    @property
    def score(self) -> float:
        """Sum of MN9 rates over groups: how much the fly wants to eat the whole truss."""
        return float(sum(self.mn9_g))


def fly_score_groups(fly: FlyJudge, idx, seed: int, tag: str = "") -> GroupEvaluation:
    res = T.solve_idx(idx)
    ug = T.group_util(res)
    sug, bit, mn9 = [], [], []
    for g, u in enumerate(ug):
        s, b = sensory_map_group(float(u))
        r = fly.poke(s, b, seed=seed, tag=f"{tag}_g{g}")
        sug.append(s); bit.append(b); mn9.append(r.rate)
    return GroupEvaluation([int(i) for i in idx], ug.tolist(), sug, bit, mn9, seed, res.mass, res.util_max)


# --- drive dictionaries for the pool --------------------------------------------
def drives_groups(idx, solve=None) -> list[dict[str, float]]:
    """v3.1 scoring as 4 separate pokes (one per member group); score = sum of MN9.

    `solve`: idx -> TrussResult (default numpy `truss.solve_idx`; pass `ccx_truss.solve_idx` for CalculiX)."""
    res = (solve or T.solve_idx)(idx)
    out = []
    for u in T.group_util(res):
        s, b = sensory_map_group(float(u))
        out.append({"sugar": s, "bitter": b})
    return out


def drive_split(idx, rot: int = 0) -> dict[str, float]:
    """Alternative scoring as ONE poke (tried, not adopted).

    Member group g drives sugar subset (g + rot) % 4. The subsets are not equivalent
    (one is ~25 Hz stronger), so the assignment rotates with the seed block and the
    bias averages out over a run instead of being fixed. Bitter uses the FULL population,
    driven by the worst overstress: per-group bitter is too weak to veto.
    """
    res = T.solve_idx(idx)
    ug = T.group_util(res)
    d: dict[str, float] = {}
    for g, u in enumerate(ug):
        s, _ = sensory_map_group(float(u))
        d[f"sugar_{(g + rot) % T.N_GROUPS}"] = s
    _, b = sensory_map_group(float(ug.max()))
    if b > 0:
        d["bitter"] = b
    return d


# --- jacket mapping v4 (first attempt, failed) ----------------------------------
JACKET_BITTER = 200.0      # Hz on EVERY group's poke when any group is overstressed: MN9 -> 0-1 Hz


def sugar_v4(u: float) -> float:
    """Concave 'H' mapping: rewards raising low groups more than topping up high ones (balance)."""
    u = min(max(u, 0.0), 1.0)
    return SUGAR_BASE + SUGAR_GAIN * 0.5 * (u + 1.0 - (1.0 - u) ** 2)


def drives_jacket(group_util, quant: float = 0.5) -> list[dict[str, float]]:
    """v4: one poke per group; sugar = H(u_g); if ANY group u > 1 every poke gets 200 Hz bitter.

    Score = sum of MN9 over the groups. A design with any overstressed member scores ~7 Hz in total
    (measured MN9 0-1 Hz at bitter 175-200), vs >= ~450 Hz for any passing design: instant rejection,
    decided inside the fly. Group utilisation = worst member in the group (ccx_jacket.utilisation)."""
    bitter = JACKET_BITTER if max(group_util) > 1.0 else 0.0
    return [{"sugar": round(sugar_v4(float(u)) / quant) * quant, "bitter": bitter} for u in group_util]


# --- jacket mapping v5 (current) ------------------------------------------------
# v4 put u 0.7-1 at sugar 110-125 Hz, where the 5-seed curve is flat (gain/noise 0.2-0.8 per 10 Hz;
# logs/phase7_4_sugar_curve.txt) and one-step-lighter designs were not tasteable. v5 moves the band to
# 30-80 Hz, the steep part (gain/noise up to 2.8), linear in u (step resolution comes first);
# the fly's own curve is concave there, which supplies the balance preference.
SUGAR_BASE_V5, SUGAR_GAIN_V5 = 30.0, 50.0


def sugar_v5(u: float) -> float:
    return SUGAR_BASE_V5 + SUGAR_GAIN_V5 * min(max(u, 0.0), 1.0)


def drives_jacket_v5(group_util, quant: float = 0.5) -> list[dict[str, float]]:
    """v5: sugar 30 + 50 u per group; if ANY group u > 1 every poke gets 200 Hz bitter (as v4)."""
    bitter = JACKET_BITTER if max(group_util) > 1.0 else 0.0
    return [{"sugar": round(sugar_v5(float(u)) / quant) * quant, "bitter": bitter} for u in group_util]


# --- MaleCNS mapping v6 (docs/malecns.md) -----------------------------------------------------
# The male fly's sugar curve (5 seeds, readout MN9_L; scripts/malecns_taste_curves.py) is dead below ~60 Hz,
# steepest at 100-120 Hz and saturating above ~170 Hz (FlyWire: steep 30-80). Same rule as the FlyWire jacket band: the 50 Hz
# window with the highest mean paired gain/std per +10 Hz step -> 70-120 Hz (4.3 vs 3.0-3.5 for neighbours).
# Bitter rules are unchanged: male bitter 60 Hz at sugar 150 -> MN9 6 Hz, >= 100 Hz -> 0 Hz.
SUGAR_BASE_M, SUGAR_GAIN_M = 70.0, 50.0


def sugar_male(u: float) -> float:
    return SUGAR_BASE_M + SUGAR_GAIN_M * min(max(u, 0.0), 1.0)


def drives_jacket_male(group_util, quant: float = 0.5) -> list[dict[str, float]]:
    """v6 jacket (MaleCNS): sugar 70 + 50 u per group; any group u > 1 -> 200 Hz bitter on every poke (as v5)."""
    bitter = JACKET_BITTER if max(group_util) > 1.0 else 0.0
    return [{"sugar": round(sugar_male(float(u)) / quant) * quant, "bitter": bitter} for u in group_util]


def drives_groups_male(idx, solve=None, quant: float = 0.5) -> list[dict[str, float]]:
    """v6 truss (MaleCNS): sugar 70 + 50 u per group; bitter as v3.1 (per group, floor 60 + 1500 x overstress, cap 200)."""
    res = (solve or T.solve_idx)(idx)
    out = []
    for u in T.group_util(res):
        u = float(u)
        over = max(u - 1.0, 0.0)
        bitter = min(BITTER_FLOOR + BITTER_GAIN * over, 200.0) if over > 0 else 0.0
        out.append({"sugar": round(sugar_male(u) / quant) * quant, "bitter": round(bitter / quant) * quant})
    return out
