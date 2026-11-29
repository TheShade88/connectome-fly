"""Exhaustive check of every jacket design lighter than the best-known 339.25 t.

usage: python scripts/jacket_optimum_enumerate.py [workers]     (default 5; resumable; about 40 min)

A shortcut that rules out designs smaller than a failing one does not work for this jacket (bigger members
attract more wave load, weight and force, so shrinking a group can make a design pass). Every one of the 642,272 lighter designs is analysed
with the exact condensed solver `jacket_fast` (same model as frame3d, which agrees with CalculiX U1 within
0.36 % on utilisation). Early exit: a design is marked failing as soon as one member exceeds 1.02; designs
never exceeding 1.02 are computed in full and listed for confirmation in CalculiX (jacket_optimum_confirm.py).
Chunks of 2,000 designs are written to results/jacket_optimum_enum/chunk_XXXX.npz (index, status, value), so the
run resumes after an interruption. Summary to the log.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np                                   # noqa: E402

OUT = ROOT / "results" / "jacket_optimum_enum"
CHUNK = 2000
THR = 1.02
BEST = (4, 2, 0, 4, 3, 2, 0)
_fj = None


def _init():
    global _fj
    from flyfea.fea.jacket_fast import FastJacket
    _fj = FastJacket()
    _fj._prepare_screen()


def _work(args):
    k, rows = args
    grid_rows = np.array(np.unravel_index(rows, (8,) * 7)).T
    status = np.zeros(len(rows), dtype=np.int8)           # 1 = fail (> THR), 0 = near (computed in full)
    value = np.zeros(len(rows), dtype=np.float32)         # fail: first member util found > THR; near: util_max
    gus = {}
    for j, d in enumerate(grid_rows):
        st, v = _fj.screen([int(x) for x in d], THR)
        if st == "fail":
            status[j], value[j] = 1, v
        else:
            value[j] = float(v.max()); gus[int(rows[j])] = v
    np.savez_compressed(OUT / f"chunk_{k:04d}.npz", rows=rows, status=status, value=value,
                        near_rows=np.array(list(gus.keys()), dtype=np.int64),
                        near_gu=np.array(list(gus.values())) if gus else np.zeros((0, 7)))
    return k, int((status == 0).sum())


if __name__ == "__main__":
    t0 = time.perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    from flyfea.fea import jacket as JK, ccx_jacket as CJ
    m = CJ.mesh()
    base = JK.design_mass(m, [0] * 7)
    per = np.array([[JK.design_mass(m, [i if k == g else 0 for k in range(7)]) - base for i in range(8)] for g in range(7)])
    grid = np.indices((8,) * 7).reshape(7, -1).T
    mass = base + per[np.arange(7)[None, :], grid].sum(axis=1)
    bk = base + per[np.arange(7), list(BEST)].sum()
    rows = np.flatnonzero(mass < bk - 1e-6)
    chunks = [(k, rows[i:i + CHUNK]) for k, i in enumerate(range(0, len(rows), CHUNK))]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [c for c in chunks if not (OUT / f"chunk_{c[0]:04d}.npz").exists()]
    print(f"lighter designs {len(rows):,} in {len(chunks)} chunks; to do {len(todo)}; workers {workers}", flush=True)
    done = len(chunks) - len(todo); near = 0
    with get_context("spawn").Pool(workers, initializer=_init) as pool:
        for k, n_near in pool.imap_unordered(_work, todo):
            done += 1; near += n_near
            if done % 10 == 0 or done == len(chunks):
                el = time.perf_counter() - t0
                print(f"  {done}/{len(chunks)} chunks, near-feasible so far {near}, {el / 60:.1f} min", flush=True)
    # summary over all chunks
    st, val, nr = [], [], []
    for c in sorted(OUT.glob("chunk_*.npz")):
        z = np.load(c); st.append(z["status"]); val.append(z["value"]); nr.append(z["near_rows"])
    st = np.concatenate(st); val = np.concatenate(val); nr = np.concatenate(nr)
    print(f"\nanalysed {len(st):,} of {len(rows):,} lighter designs; failing (> {THR}) {int((st == 1).sum()):,}; "
          f"computed in full {int((st == 0).sum()):,}, of which util_max <= {THR}: {int(((st == 0) & (val <= THR)).sum())}, "
          f"<= 1.0: {int(((st == 0) & (val <= 1.0)).sum())}")
    print(f"{(time.perf_counter() - t0) / 60:.1f} min")
