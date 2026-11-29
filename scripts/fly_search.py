"""Run the fly-judged search on the truss or the jacket (the method of the paper/report).

usage: python scripts/fly_search.py truss|jacket [guided|blind] [iters] [workers] [flywire|malecns] [pre8|starts2]

The real fly (FlyWire connectome, LIF model via flypoke) is the only judge: for each start it tastes
the incumbent and a proposal (one poke per member group, MN9 rate summed) and keeps the proposal if
it tastes at least as good. It never sees mass. Seeds reproduce the reported runs:
  truss  guided: fly seeds 6000+, proposal rng 200+, race band 8 Hz,  taste v3.1 (per-group bitter floor)
  jacket guided: fly seeds 7000+, proposal rng 700+, race band 11 Hz, taste v5 (sugar 30+50u, global bitter)
  malecns: the male fly (MaleCNS v1.0, docs/malecns.md), taste v6 (sugar 70+50u, same bitter rules)
  pre8:    (male fly only) score = MN9 + its 8 sugar-selective premotor inputs; racing band x4.9 (docs/malecns.md)
  starts2: (jacket) four more starting designs (ablation starts 4-7), fly seeds 7600+, proposal rng 720+
Every poke is logged with its seed (logs/fly_calls_w*.jsonl); jacket analyses are cached in
logs/jacket_solves.jsonl. Output: results/fly_search_<struct>_<proposals>.csv.
"""
import csv, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
from flyfea import optimise as O
from flyfea.brain.pool import FlyPool

STRUCT = sys.argv[1] if len(sys.argv) > 1 else "truss"
PROPS = sys.argv[2] if len(sys.argv) > 2 else "guided"
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 3
CONNECTOME = sys.argv[5] if len(sys.argv) > 5 else "flywire"
PRE8 = len(sys.argv) > 6 and sys.argv[6] == "pre8"
STARTS2 = len(sys.argv) > 6 and sys.argv[6] == "starts2"
PRE8_BODIES = [11127, 26764, 10673, 11179, 523679, 12364, 10881, 12752]   # MaleCNS body IDs (docs/malecns.md)
CFG = {"truss": dict(problem=O.TrussProblem, drives=O.drives_truss_v31, seed=6000, rng=200, race=8.0, unit=1.0,
                     starts=[[6, 6, 6, 6], [7, 7, 7, 7], [5, 7, 6, 4], [4, 4, 7, 7]]),
       "jacket": dict(problem=O.JacketProblem, drives=O.drives_jacket_v5, seed=7000, rng=700, race=11.0, unit=1e3,
                      starts=[[7, 7, 7, 7, 7, 7, 7], [5, 5, 7, 7, 7, 7, 7], [6, 4, 5, 7, 6, 5, 4], [7, 5, 4, 6, 7, 4, 6]])}[STRUCT]
if CONNECTOME == "malecns":
    CFG["drives"] = {"truss": O.drives_truss_v6_male, "jacket": O.drives_jacket_v6_male}[STRUCT]
NAME = f"{STRUCT}_{PROPS}" + ("" if CONNECTOME == "flywire" else f"_{CONNECTOME}") + ("_pre8" if PRE8 else "")
if STARTS2:
    assert STRUCT == "jacket"
    CFG.update(starts=[[7, 7, 1, 4, 5, 4, 2], [7, 5, 3, 7, 7, 7, 6], [6, 4, 0, 7, 4, 2, 0], [6, 5, 4, 4, 6, 3, 7]], seed=7600, rng=720)
    NAME += "_starts2"
if PRE8:
    assert CONNECTOME == "malecns", "the premotor read-out is defined for the male fly"
    CFG["race"] = float(round(CFG["race"] * 4.9))   # 11 -> 54 Hz on the jacket, as in the reported run

if __name__ == "__main__":
    t0 = time.perf_counter(); P = CFG["problem"]()
    print(f"fly search: {STRUCT}, {PROPS} proposals, fly={CONNECTOME}, {len(CFG['starts'])} starts x {ITERS} iterations", flush=True)
    with FlyPool(n_workers=WORKERS, connectome=CONNECTOME, extra_bodies=PRE8_BODIES if PRE8 else None) as pool:
        rows, finals = O.run(P, O.FlyJudgeArm(pool, CFG["drives"], add_extra=PRE8), CFG["starts"], ITERS, proposals=PROPS,
                             seed_base=CFG["seed"], rng_base=CFG["rng"], race_hz=CFG["race"],
                             tag=f"fly_{NAME}", log=lambda s: print(s, flush=True))
        n = pool.n_real
    Path("results").mkdir(exist_ok=True)
    with open(f"results/fly_search_{NAME}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for k, (c, r) in enumerate(finals):
        print(f"start {k}: {CFG['starts'][k]} -> {c}  {r['mass'] / CFG['unit']:.1f}  feasible {r['feasible']}  "
              f"({100 * (r['mass'] / P.optimum - 1):+.1f} % vs reference optimum)")
    print(f"{n} real pokes, {(time.perf_counter() - t0) / 60:.1f} min")
