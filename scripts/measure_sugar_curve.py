"""Measure MN9 vs sugar properly (5 seeds) to place the jacket sugar band.

usage: uv run python scripts/measure_sugar_curve.py

Sugar 30-130 Hz in 10 Hz steps, bitter 0, seeds 7200-7204, 1 s trial, MN9 right (same poke as
every optimiser run). Reports mean, std, and the paired slope between neighbouring levels
(same seed) with its signal-to-noise ratio: the band where one sugar step is most reliably
tasted is where the jacket's high-utilisation steps should land.
Output: results/phase7_sugar_curve.csv; log via Tee.
"""
import csv, sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.brain.pool import FlyPool

LEVELS = list(range(30, 131, 10))
SEEDS = [7200 + k for k in range(5)]

if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs = [({"sugar": float(s), "bitter": 0.0}, seed, f"p7_curve_s{s}") for seed in SEEDS for s in LEVELS]
    with FlyPool(n_workers=3) as pool:
        res = pool.map(jobs)
    M = np.array([r.mn9_r for r in res]).reshape(len(SEEDS), len(LEVELS))   # (seeds, levels)
    with open("results/phase7_sugar_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sugar_hz"] + [f"seed_{s}" for s in SEEDS] + ["mean", "std"])
        for j, s in enumerate(LEVELS):
            w.writerow([s] + M[:, j].tolist() + [round(M[:, j].mean(), 2), round(M[:, j].std(ddof=1), 2)])
    print("sugar  MN9 per seed                      mean    std")
    for j, s in enumerate(LEVELS):
        print(f"{s:5d}  {np.array2string(M[:, j], precision=0):34s} {M[:, j].mean():6.1f} {M[:, j].std(ddof=1):6.1f}")
    print("\npaired step (same seed), +10 Hz sugar:   mean gain   std   gain/std")
    for j in range(len(LEVELS) - 1):
        d = M[:, j + 1] - M[:, j]
        print(f"  {LEVELS[j]:3d} -> {LEVELS[j + 1]:3d}                          {d.mean():6.1f}  {d.std(ddof=1):5.1f}  {d.mean() / max(d.std(ddof=1), 1e-9):6.2f}")
    print(f"\n{len(jobs)} pokes, {(time.perf_counter() - t0) / 60:.1f} min")
