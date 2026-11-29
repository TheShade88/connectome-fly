"""Measure the MaleCNS taste curves (5 seeds), used to place its sugar band (taste v6, docs/malecns.md).

usage: python scripts/malecns_taste_curves.py

  sugar curve   sugar 40-200 Hz in 10 Hz steps, bitter 0, seeds 9300-9304 (5), 1 s trial
  bitter curve  bitter 0/30/60/100/150/200 Hz at sugar 150 and 200 Hz, seeds 9310-9312 (3)
Readout PokeResult.rate (MN9_L on MaleCNS). Reports mean, std and the paired +10 Hz step
(same seed) with gain/std, the quantity used to place the FlyWire band.
Outputs: results/malecns_sugar_curve.csv, results/malecns_bitter_curve.csv.
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
import numpy as np                                   # noqa: E402
from flyfea.brain.pool import FlyPool                      # noqa: E402

SUGAR = list(range(40, 201, 10))
SEEDS = [9300 + k for k in range(5)]
BITTER = [0, 30, 60, 100, 150, 200]
B_SUGAR = [150, 200]
B_SEEDS = [9310 + k for k in range(3)]

if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs = [({"sugar": float(s)}, seed, f"p9_sugar_s{s}") for seed in SEEDS for s in SUGAR]
    jobs += [({"sugar": float(s), "bitter": float(b)}, seed, f"p9_bitter_s{s}_b{b}")
             for s in B_SUGAR for seed in B_SEEDS for b in BITTER]
    with FlyPool(n_workers=3, connectome="malecns") as pool:
        res = pool.map(jobs)
        n_real = pool.n_real
    rates = np.array([r.rate for r in res])
    M = rates[: len(SEEDS) * len(SUGAR)].reshape(len(SEEDS), len(SUGAR))
    B = rates[len(SEEDS) * len(SUGAR):].reshape(len(B_SUGAR), len(B_SEEDS), len(BITTER))

    with open(ROOT / "results" / "malecns_sugar_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sugar_hz"] + [f"seed_{s}" for s in SEEDS] + ["mean", "std"])
        for j, s in enumerate(SUGAR):
            w.writerow([s] + M[:, j].tolist() + [round(M[:, j].mean(), 2), round(M[:, j].std(ddof=1), 2)])
    with open(ROOT / "results" / "malecns_bitter_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sugar_hz", "bitter_hz"] + [f"seed_{s}" for s in B_SEEDS] + ["mean"])
        for i, s in enumerate(B_SUGAR):
            for k, b in enumerate(BITTER):
                w.writerow([s, b] + B[i, :, k].tolist() + [round(B[i, :, k].mean(), 2)])

    print("MaleCNS (readout MN9_L)\nsugar  MN9 per seed                      mean    std")
    for j, s in enumerate(SUGAR):
        print(f"{s:5d}  {np.array2string(M[:, j], precision=0):34s} {M[:, j].mean():6.1f} {M[:, j].std(ddof=1):6.1f}")
    print("\npaired step (same seed), +10 Hz sugar:   mean gain   std   gain/std")
    for j in range(len(SUGAR) - 1):
        d = M[:, j + 1] - M[:, j]
        print(f"  {SUGAR[j]:3d} -> {SUGAR[j + 1]:3d}                          {d.mean():6.1f}  {d.std(ddof=1):5.1f}  "
              f"{d.mean() / max(d.std(ddof=1), 1e-9):6.2f}")
    print("\nbitter curve: MN9 mean over 3 seeds (per-seed in csv)")
    print("sugar \\ bitter " + "".join(f"{b:>8d}" for b in BITTER))
    for i, s in enumerate(B_SUGAR):
        print(f"{s:14d} " + "".join(f"{B[i, :, k].mean():8.1f}" for k in range(len(BITTER))))
    print(f"\n{n_real} real pokes, {(time.perf_counter() - t0) / 60:.1f} min")
