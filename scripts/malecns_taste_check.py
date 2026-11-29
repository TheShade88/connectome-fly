"""Pre-check: does the MaleCNS jacket mapping v6 (sugar 70 + 50u, global bitter 200 Hz)
behave as intended with real male-fly pokes? Same tests, utilisation vectors, seeds (7100-7104) and pass
rules as the FlyWire v5 pre-check (`jacket_taste_check.py`):
  rejection   passing best-known vs the same with bay-3 braces at u = 1.02: failing lower by > 200 Hz, 5/5 seeds
  step        bay-2 braces one step lighter (u 0.78 -> 0.97): mean gain > 0 and >= 4/5 seeds
  step_low    mud braces one step lighter (u 0.48 -> 0.66): mean gain > 0 and >= 4/5 seeds
  balance     reported, not gated (step resolution comes first)
Score = sum of 7 readout MN9 rates (MN9_L on MaleCNS). Pokes logged to logs/fly_calls_malecns_w*.jsonl.

usage: python scripts/malecns_taste_check.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np                                   # noqa: E402
from flyfea.brain.taste import drives_jacket_male          # noqa: E402
from flyfea.brain.pool import FlyPool                      # noqa: E402
from jacket_taste_check import SEEDS, TESTS          # noqa: E402  (same tests as the FlyWire v5 check)

if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs, index = [], []
    for name, (a, b, _, _) in TESTS.items():
        for s in SEEDS:
            for which, u in (("a", a), ("b", b)):
                d = drives_jacket_male(u)
                index.append((name, s, which, len(jobs), len(jobs) + len(d)))
                jobs += [(x, s, f"p9_check_v6_{name}_{which}_s{s}") for x in d]
    with FlyPool(n_workers=3, connectome="malecns") as pool:
        res = pool.map(jobs)
        n_real = pool.n_real
    score = {(n, s, w): sum(r.rate for r in res[i:j]) for n, s, w, i, j in index}
    ok = True
    for name, (_, _, la, lb) in TESTS.items():
        da = np.array([score[(name, s, "a")] for s in SEEDS]); db = np.array([score[(name, s, "b")] for s in SEEDS])
        diff = da - db
        print(f"{name:9s} {la:27s} {np.round(da).astype(int)}  vs  {lb:24s} {np.round(db).astype(int)}  "
              f"-> diff mean {diff.mean():+6.1f} Hz (min {diff.min():+.0f}, max {diff.max():+.0f}), "
              f"{np.sum(diff > 0)}/5 seeds favour '{la}'")
        if name == "balance":
            continue
        if name == "rejection":
            ok &= bool(np.all(diff > 200))
        else:
            ok &= bool(diff.mean() > 0 and np.sum(diff > 0) >= 4)
    print(f"\n{n_real} real pokes, {(time.perf_counter() - t0) / 60:.1f} min")
    print(f"CHECK: {'PASS' if ok else 'FAIL'}")
