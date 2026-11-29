"""Confirm the borderline cases of the exhaustive enumeration in CalculiX.

usage: python scripts/jacket_optimum_confirm.py

The enumeration (jacket_optimum_enumerate.py, fast exact numpy model) marks a design failing as soon as one
member exceeds 1.02. Because numpy and CalculiX U1 differ by up to about 0.4 % in utilisation, every
lighter design that is close to the limit is re-analysed in CalculiX (the model of record):
  - all designs computed in full (no member above 1.02), and
  - all designs marked failing whose first member found above 1.02 is at most 1.05
    (a margin of more than ten times the measured solver difference).
A lighter design that passes in CalculiX would beat the best-known 339.3 t design.
New solves go to logs/jacket_solves_optimum.jsonl. Output: results/jacket_optimum_confirm.csv.
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                   # noqa: E402
from flyfea.fea import jacket_eval as EV                 # noqa: E402

P11 = ROOT / "logs" / "jacket_solves_optimum.jsonl"

if __name__ == "__main__":
    t0 = time.perf_counter()
    st, val, rows = [], [], []
    for c in sorted((ROOT / "results" / "jacket_optimum_enum").glob("chunk_*.npz")):
        z = np.load(c); st.append(z["status"]); val.append(z["value"]); rows.append(z["rows"])
    st, val, rows = np.concatenate(st), np.concatenate(val), np.concatenate(rows)
    sel = (st == 0) | ((st == 1) & (val <= 1.05))
    designs = [tuple(int(x) for x in np.unravel_index(r, (8,) * 7)) for r in rows[sel]]
    print(f"enumerated {len(st):,} lighter designs; borderline for CalculiX: {len(designs)} "
          f"(computed in full {int((st == 0).sum())}, failing at <= 1.05: {int(((st == 1) & (val <= 1.05)).sum())})", flush=True)
    EV._load(); EV.LEDGER = P11
    if P11.exists():
        for line in P11.read_text().splitlines():
            r = json.loads(line)
            if r.get("model") == EV.MODEL_VERSION:
                EV._cache[tuple(r["idx"])] = r
    res = []
    for k in range(0, len(designs), 40):
        res += EV.evaluate_many(designs[k:k + 40], workers=4, tag="p11_confirm")
        print(f"   {len(res)} confirmed, passing in CalculiX so far: {sum(r['feasible'] for r in res)}", flush=True)
    with open(ROOT / "results" / "jacket_optimum_confirm.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["idx", "mass_t", "numpy_status", "numpy_value", "ccx_util_max", "ccx_feasible"])
        for d, s_, v, r in zip(designs, st[sel], val[sel], res):
            w.writerow([list(d), round(r["mass"] / 1e3, 3), "full" if s_ == 0 else "fail>1.02", round(float(v), 4), r["util_max"], r["feasible"]])
    ok = [r for r in res if r["feasible"]]
    if res:
        lo = min(r["util_max"] for r in res)
        print(f"lowest CalculiX peak utilisation among the borderline lighter designs: {lo:.4f}")
    print(f"RESULT: {len(ok)} lighter design(s) pass in CalculiX" + ("" if not ok else ": " + ", ".join(f"{r['idx']} {r['mass'] / 1e3:.2f} t" for r in ok)))
    print(f"{(time.perf_counter() - t0) / 60:.1f} min")
