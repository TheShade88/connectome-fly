"""Pre-check: does the jacket taste mapping (v5 current; v4 the first attempt, failed) behave as intended with REAL fly pokes?

usage: uv run python scripts/jacket_taste_check.py [v5|v4]   (v4 = first attempt, failed)

Scores (sum of 7 MN9 rates) on 5 seeds for utilisation vectors (no FEA needed):
  balance     best-known utils [0.92,0.73,0.48,0.87,0.78,0.88,0.39] vs uniform at the same mean (0.721)
  rejection   best-known (passing) vs the same with bay-3 braces at u = 1.02 (fails)
  step        best-known vs bay-2 braces one catalogue step lighter (u 0.78 -> 0.97, others fixed)
  step_low    best-known vs mud braces one step lighter (u 0.48 -> 0.66)
Pass (gated): failing < passing by > 200 Hz on every seed; each step test: mean gain > 0 and >= 4/5 seeds.
Balance is reported, not gated (step resolution comes first).
Every poke logged with its seed (logs/fly_calls_w*.jsonl).
"""
import sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.brain.taste import drives_jacket, drives_jacket_v5
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v5"
DRIVES = drives_jacket_v5 if VERSION == "v5" else drives_jacket
from flyfea.brain.pool import FlyPool

BEST = [0.92, 0.73, 0.48, 0.87, 0.78, 0.88, 0.39]
TESTS = {
    "balance": ([0.721] * 7, BEST, "balanced", "unbalanced"),
    "rejection": (BEST, BEST[:5] + [1.02] + BEST[6:], "passing", "failing (bay 3 at 1.02)"),
    "step": (BEST[:4] + [0.97] + BEST[5:], BEST, "bay 2 one step lighter", "best-known"),
    "step_low": (BEST[:2] + [0.66] + BEST[3:], BEST, "mud braces one step lighter", "best-known"),
}
SEEDS = [7100 + k for k in range(5)]

if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs, index = [], []
    for name, (a, b, _, _) in TESTS.items():
        for s in SEEDS:
            for which, u in (("a", a), ("b", b)):
                d = DRIVES(u)
                index.append((name, s, which, len(jobs), len(jobs) + len(d)))
                jobs += [(x, s, f"p7_check_{VERSION}_{name}_{which}_s{s}") for x in d]
    with FlyPool(n_workers=3) as pool:
        res = pool.map(jobs)
        n_real = pool.n_real
    score = {(n, s, w): sum(r.mn9_r for r in res[i:j]) for n, s, w, i, j in index}
    ok = True
    for name, (_, _, la, lb) in TESTS.items():
        da = np.array([score[(name, s, "a")] for s in SEEDS]); db = np.array([score[(name, s, "b")] for s in SEEDS])
        diff = da - db
        print(f"{name:9s} {la:24s} {np.round(da).astype(int)}  vs  {lb:24s} {np.round(db).astype(int)}  "
              f"-> diff mean {diff.mean():+6.1f} Hz (min {diff.min():+.0f}, max {diff.max():+.0f}), {np.sum(diff > 0)}/5 seeds favour '{la}'")
        if name == "balance":
            continue                     # reported, not gated (step resolution comes first)
        if name == "rejection":
            ok &= bool(np.all(diff > 200))
        else:
            ok &= bool(diff.mean() > 0 and np.sum(diff > 0) >= 4)
    print(f"\n{n_real} real pokes, {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"CHECK: {'PASS' if ok else 'FAIL'}")
