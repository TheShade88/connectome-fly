"""Statically indeterminate planar truss, direct stiffness method, numpy only.

Geometry: 3-bay Pratt/Warren hybrid, 9 m span, 3 m deep, with CROSSED diagonals
in every bay. 8 nodes, 16 members, pin + roller -> 13 free DOF, 16 + 3 = 19
unknowns: degree of static indeterminacy 3. Resizing any group redistributes
force between the crossed diagonals and the chords, so member sizing is coupled.

Members are sized in 4 groups (design variables), each drawn from a discrete
section catalog.

Units: m, N, Pa, kg.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

E = 200e9            # Pa, steel
RHO = 7850.0         # kg/m3
SIG_ALLOW = 200e6    # Pa

# --- geometry ---------------------------------------------------------------
NODES = np.array([
    [0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0],   # 0-3 bottom chord
    [0.0, 3.0], [3.0, 3.0], [6.0, 3.0], [9.0, 3.0],   # 4-7 top chord
])
# (i, j, group)
MEMBERS = np.array([
    (0, 1, 0), (1, 2, 0), (2, 3, 0),                   # bottom chord
    (4, 5, 1), (5, 6, 1), (6, 7, 1),                   # top chord
    (0, 4, 2), (1, 5, 2), (2, 6, 2), (3, 7, 2),        # verticals
    (0, 5, 3), (1, 4, 3), (1, 6, 3), (2, 5, 3), (2, 7, 3), (3, 6, 3),   # crossed diagonals
])
GROUP_NAMES = ["bottom chord", "top chord", "verticals", "diagonals"]
N_GROUPS = 4

# supports: node 0 pinned, node 3 roller (y only)
FIXED_DOF = np.array([0, 1, 7])
# loads: 50 kN down at bottom nodes 1 and 2
LOADS = np.zeros(2 * len(NODES))
LOADS[2 * 1 + 1] = -50e3
LOADS[2 * 2 + 1] = -50e3

# section catalog: cross-sectional areas, mm^2, ~x1.5 steps
CATALOG_MM2 = np.array([100, 150, 220, 330, 500, 750, 1100, 1650], dtype=float)
CATALOG = CATALOG_MM2 * 1e-6
N_CAT = len(CATALOG)

_d = NODES[MEMBERS[:, 1]] - NODES[MEMBERS[:, 0]]
LENGTHS = np.linalg.norm(_d, axis=1)
_c, _s = _d[:, 0] / LENGTHS, _d[:, 1] / LENGTHS
FREE_DOF = np.setdiff1d(np.arange(2 * len(NODES)), FIXED_DOF)


@dataclass
class TrussResult:
    forces: np.ndarray      # N, +tension
    stresses: np.ndarray    # Pa
    util: np.ndarray        # |sigma| / sigma_allow per member
    mass: float             # kg
    areas: np.ndarray       # m^2 per member

    @property
    def util_max(self) -> float:
        return float(self.util.max())

    @property
    def util_mean(self) -> float:
        return float(self.util.mean())

    @property
    def overstress(self) -> float:
        return max(0.0, self.util_max - 1.0)

    @property
    def feasible(self) -> bool:
        return self.util_max <= 1.0


def solve(group_areas: np.ndarray) -> TrussResult:
    """Linear static solve for member areas given per group (m^2)."""
    A = np.asarray(group_areas, dtype=float)[MEMBERS[:, 2]]
    k = E * A / LENGTHS
    ndof = 2 * len(NODES)
    K = np.zeros((ndof, ndof))
    for m, (i, j, _) in enumerate(MEMBERS):
        t = np.array([-_c[m], -_s[m], _c[m], _s[m]])
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(dofs, dofs)] += k[m] * np.outer(t, t)
    u = np.zeros(ndof)
    Kff = K[np.ix_(FREE_DOF, FREE_DOF)]
    u[FREE_DOF] = np.linalg.solve(Kff, LOADS[FREE_DOF])
    forces = np.empty(len(MEMBERS))
    for m, (i, j, _) in enumerate(MEMBERS):
        t = np.array([-_c[m], -_s[m], _c[m], _s[m]])
        forces[m] = k[m] * t @ u[[2 * i, 2 * i + 1, 2 * j, 2 * j + 1]]
    stresses = forces / A
    return TrussResult(forces, stresses, np.abs(stresses) / SIG_ALLOW, float(RHO * (A * LENGTHS).sum()), A)


def solve_idx(idx) -> TrussResult:
    """Solve for a design given as catalog indices, one per group."""
    return solve(CATALOG[np.asarray(idx, dtype=int)])


def brute_force() -> tuple[np.ndarray, list[TrussResult]]:
    """Every catalog combination. Returns (idx array, results) in the same order."""
    grids = np.stack(np.meshgrid(*[np.arange(N_CAT)] * N_GROUPS, indexing="ij"), -1).reshape(-1, N_GROUPS)
    return grids, [solve_idx(g) for g in grids]


def true_optimum():
    """Minimum-mass feasible design over the whole catalog (the grading reference)."""
    grids, res = brute_force()
    best = None
    for g, r in zip(grids, res):
        if r.feasible and (best is None or r.mass < best[1].mass):
            best = (g, r)
    return best


def group_util(res: TrussResult) -> np.ndarray:
    """Max utilisation within each member group (one number per design variable)."""
    return np.array([res.util[MEMBERS[:, 2] == g].max() for g in range(N_GROUPS)])
