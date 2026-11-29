"""Ablation: same search, judge swapped (A2 surrogate, A3 noisy surrogate, A4 linear) x proposals.

usage: python scripts/ablation.py [truss|jacket] [iters] [arms]   (arms: comma list of A2,A3,A4,A5,M2,M3; default A2,A3,A4)

Arms:
  A2 surrogate   measured mean fly curve, no noise          (is the fly just a smooth concave curve?)
  A3 noisy       A2 + measured per-poke noise, racing on    (does the fly add anything beyond a noisy curve?)
  A4 linear      sum of u_g, same veto                       (does the saturating shape matter?)
  A5 shuffled    degree-preserving shuffled connectome: measured MN9 = 0 for all inputs -> constant judge
  M2 / M3        as A2 / A3 but with the MALE fly's measured curve (MaleCNS, left MN9) and its taste
                 mapping (sugar 70 + 50u, same bitter rules): is the male fly just its own curve?
  x  guided / blind proposals
20 starts per arm: the 4 starts used by the real-fly runs + 16 random feasible designs (seed 11).
Taste mapping as the real fly: truss v3.1 (per-group bitter floor), jacket v5 (global bitter).
Outputs: results/phase8_ablation_<struct>_summary.csv (one row per arm x start),
         results/phase8_ablation_<struct>_traces.csv (current mass per iteration), console log via Tee.
"""
import csv, sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea import optimise as O

STRUCT = sys.argv[1] if len(sys.argv) > 1 else "truss"
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 80
N_STARTS = 20

if STRUCT == "truss":
    P = O.TrussProblem(); drives = O.drives_truss_v31; drives_m = O.drives_truss_v6_male; race = 8.0; unit = 1.0
    fly_starts = [[6, 6, 6, 6], [7, 7, 7, 7], [5, 7, 6, 4], [4, 4, 7, 7]]
    rng = np.random.default_rng(11); pool = []
    while len(pool) < N_STARTS - 4:
        d = rng.integers(0, 8, 4).tolist()
        if P.evaluate_many([d])[0]["feasible"] and d not in fly_starts + pool:
            pool.append(d)
else:
    P = O.JacketProblem(); drives = O.drives_jacket_v5; drives_m = O.drives_jacket_v6_male; race = 11.0; unit = 1e3
    fly_starts = [[7, 7, 7, 7, 7, 7, 7], [5, 5, 7, 7, 7, 7, 7], [6, 4, 5, 7, 6, 5, 4], [7, 5, 4, 6, 7, 4, 6]]
    feas = [eval(r["idx"]) for r in csv.DictReader(open("results/phase7_random_pool.csv")) if r["feasible"] == "True"]
    rng = np.random.default_rng(11)
    pool = [feas[i] for i in rng.choice(len(feas), N_STARTS - 4, replace=False)]
STARTS = fly_starts + pool
ALL_ARMS = {"A2 surrogate": O.SurrogateJudge(drives, noise=False),
        "A3 noisy surrogate": O.SurrogateJudge(drives, noise=True),
        "A4 linear": O.LinearJudge(), "A5 shuffled connectome": O.ConstantJudge(),
        "M2 male surrogate": O.SurrogateJudge(drives_m, noise=False, curve=O.MALE_CURVE),
        "M3 male noisy surrogate": O.SurrogateJudge(drives_m, noise=True, curve=O.MALE_CURVE)}
SEL = (sys.argv[3] if len(sys.argv) > 3 else "A2,A3,A4").split(",")
ARMS = {k: v for k, v in ALL_ARMS.items() if k[:2] in SEL}
SUFFIX = "" if SEL == ["A2", "A3", "A4"] else "_" + "_".join(SEL)

if __name__ == "__main__":
    t0 = time.perf_counter()
    summ, traces = [], []
    opt = P.optimum
    print(f"ablation on the {STRUCT}: {len(STARTS)} starts x {ITERS} iterations; optimum {opt / unit:.1f}", flush=True)
    for arm, judge in ARMS.items():
        for props in ("guided", "blind"):
            print(f"{arm} / {props}", flush=True)
            rows, finals = O.run(P, judge, STARTS, ITERS, proposals=props, race_hz=race, tag=f"p8_{STRUCT}_{arm[:2]}_{props}",
                                 log=lambda s: print(s, flush=True))
            for k in range(len(STARTS)):
                rk = [r for r in rows if r["start"] == k]
                masses = [r["cur_mass"] for r in rk]
                hit = [r["iter"] for r in rk if r["cur_feasible"] and r["cur_mass"] <= 1.01 * opt]   # must PASS all checks
                summ.append({"struct": STRUCT, "arm": arm, "proposals": props, "start": k, "start_idx": str(STARTS[k]),
                             "final_idx": str(finals[k][0]), "final_mass": round(finals[k][1]["mass"] / unit, 3),
                             "final_feasible": finals[k][1]["feasible"], "gap_pct": round(100 * (finals[k][1]["mass"] / opt - 1), 2),
                             "hit_1pct_at_iter": hit[0] if hit else "", "infeasible_ever_held": any(not r["cur_feasible"] for r in rk),
                             "success": bool(finals[k][1]["feasible"] and finals[k][1]["mass"] <= 1.01 * opt)})
                traces += [{"arm": arm, "proposals": props, "start": k, "iter": r["iter"], "cur_mass": round(r["cur_mass"] / unit, 3), "cur_feasible": r["cur_feasible"]} for r in rk]
            fm = np.array([s["gap_pct"] for s in summ if s["arm"] == arm and s["proposals"] == props])
            sel = [s for s in summ if s["arm"] == arm and s["proposals"] == props]
            nh = sum(1 for s in sel if s["success"]); nf = sum(1 for s in sel if not s["final_feasible"]); ni = sum(1 for s in sel if s["infeasible_ever_held"])
            print(f"   -> success (passes, within 1 %): {nh}/{len(STARTS)}; ended failing: {nf}; ever held a failing design: {ni}; "
                  f"final gap median {np.median(fm):.1f} % (IQR {np.percentile(fm, 25):.1f} to {np.percentile(fm, 75):.1f})", flush=True)
    for name, data in (("summary", summ), ("traces", traces)):
        with open(f"results/phase8_ablation_{STRUCT}{SUFFIX}_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
    print(f"\nwrote results/phase8_ablation_{STRUCT}{SUFFIX}_summary.csv / _traces.csv; {(time.perf_counter() - t0) / 60:.1f} min")
