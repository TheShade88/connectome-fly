"""Verify the fast condensed solver `jacket_fast` against `frame3d` and against CalculiX.

usage: python scripts/jacket_fast_check.py

(1) loads: `FastJacket.loads` vs `jacket_loads.design_loads`, max abs difference, 12 designs;
(2) section forces and group utilisation: fast vs frame3d (same model, full mesh), 12 designs
    (best-known, OC4-like, all-small, all-large, 8 random, seed 5);
(3) group utilisation: fast vs CalculiX ledger values for 200 random ledger designs;
(4) timing per design.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                   # noqa: E402
from flyfea.fea import ccx_jacket as CJ, frame3d as F3, jacket_loads as LD, jacket_eval as EV   # noqa: E402
from flyfea.fea.jacket_fast import FastJacket            # noqa: E402

if __name__ == "__main__":
    t0 = time.perf_counter(); fj = FastJacket(); print(f"precompute {time.perf_counter() - t0:.1f} s; joints {len(fj.joints)}, free joint DOFs {len(fj.jdof_free)}")
    m = fj.m
    rng = np.random.default_rng(5)
    designs = [[4, 2, 0, 4, 3, 2, 0], [5, 5, 7, 7, 7, 7, 7], [0] * 7, [7] * 7] + [rng.integers(0, 8, 7).tolist() for _ in range(8)]
    worst_F = worst_sf = worst_gu = 0.0
    for d in designs:
        L1 = LD.design_loads(m, d); L2 = fj.loads(d)
        worst_F = max(worst_F, max(np.abs(a[1] - b).max() / np.abs(a[1]).max() for a, b in zip(L1, L2)))
        sf1, _ = F3.solve(m, d, L1); sf2 = fj.section_forces(d, L2)
        worst_sf = max(worst_sf, np.abs(sf1 - sf2).max() / np.abs(sf1).max())
        _, gu1, _ = CJ.utilisation(m, d, sf1, fj.names); gu2, _ = fj.group_util(d)
        worst_gu = max(worst_gu, np.abs(gu1 - gu2).max() / max(gu1.max(), 1e-9))
        print(f"  {d}: util_max frame3d {gu1.max():.6f}  fast {gu2.max():.6f}")
    print(f"(1) loads max rel diff {worst_F:.2e}; (2) section forces max rel diff {worst_sf:.2e}; group util max rel diff {worst_gu:.2e}")
    led = list(EV.cached().values())
    pick = np.random.default_rng(6).choice(len(led), 200, replace=False)
    diffs, flips = [], 0
    for k in pick:
        r = led[k]; gu, um = fj.group_util(r["idx"])
        diffs.append(np.abs(gu - np.array(r["group_util"])).max())
        flips += (um <= 1.0) != r["feasible"]
    diffs = np.array(diffs)
    print(f"(3) fast vs CalculiX, 200 ledger designs: group util max abs diff median {np.median(diffs):.4f}, 99 % {np.percentile(diffs, 99):.4f}, "
          f"max {diffs.max():.4f}; pass/fail disagreements {flips}")
    t = time.perf_counter(); n = 0
    for d in (rng.integers(0, 8, 7).tolist() for _ in range(50)):
        fj.group_util(d); n += 1
    print(f"(4) {1000 * (time.perf_counter() - t) / n:.1f} ms per design (single process)")
