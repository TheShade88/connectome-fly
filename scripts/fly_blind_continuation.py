"""The REAL fly with BLIND proposals on the jacket ("the fly without help").

usage: uv run python scripts/fly_blind_continuation.py [iters] [part]
  part 1: from the 4 starts of the guided fly runs (fly seeds 7700+, rng 720+)
  part 2: resume each start from its part-1 final design (fly seeds 7800+, rng 730+)
Same search as every other arm (`flyfea.optimise.run`), proposals = "blind": random +-1 on one
group or compound (+1 / -1), no FEA information. Judge = the real fly (taste v5, FlyPool 3 workers).
Outputs results/phase8_fly_blind_jacket_part<k>.csv, console log via Tee.
"""
import csv, sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
from flyfea import optimise as O
from flyfea.brain.pool import FlyPool

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
PART = int(sys.argv[2]) if len(sys.argv) > 2 else 1
STARTS = [[7, 7, 7, 7, 7, 7, 7], [5, 5, 7, 7, 7, 7, 7], [6, 4, 5, 7, 6, 5, 4], [7, 5, 4, 6, 7, 4, 6]]
if PART == 2:
    rows = list(csv.DictReader(open("results/phase8_fly_blind_jacket_part1.csv")))
    last = max(int(r["iter"]) for r in rows)
    STARTS = [eval(next(r["cur"] for r in rows if int(r["start"]) == k and int(r["iter"]) == last)) for k in range(4)]

if __name__ == "__main__":
    t0 = time.perf_counter()
    P = O.JacketProblem()
    print(f"real fly, BLIND proposals, jacket, part {PART}: starts {STARTS}, {ITERS} iterations", flush=True)
    with FlyPool(n_workers=3) as pool:
        judge = O.FlyJudgeArm(pool, O.drives_jacket_v5)
        rows, finals = O.run(P, judge, STARTS, ITERS, proposals="blind", seed_base=7600 + 100 * PART,
                             rng_base=710 + 10 * PART, race_hz=11.0, tag=f"p8_flyblind_p{PART}",
                             log=lambda s: print(s, flush=True))
        n = pool.n_real
    for r in rows:
        r["cur_mass_t"] = round(r.pop("cur_mass") / 1e3, 2)
    with open(f"results/phase8_fly_blind_jacket_part{PART}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for k, (c, r) in enumerate(finals):
        print(f"start {k}: final {c} {r['mass'] / 1e3:.1f} t feasible {r['feasible']} ({100 * (r['mass'] / P.optimum - 1):+.1f} % vs best-known)")
    print(f"{n} real pokes, {(time.perf_counter() - t0) / 60:.1f} min; wrote results/phase8_fly_blind_jacket_part{PART}.csv")
