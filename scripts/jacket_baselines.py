"""Conventional baselines on the jacket (no fly) -> best-known feasible mass.

usage: uv run python scripts/jacket_baselines.py [fsd|random|de|all]

  fsd    -- stress-ratio resize loop from the heaviest design (each group -> smallest catalogue
            section with A >= A * u_g / 0.95), then a discrete local descent (try every
            single-group one-step shrink, keep the lightest feasible, repeat)
  random -- pool of 2,000 uniform random designs (seed 7); random-search curves are drawn
            from this pool at budgets 50 / 200 / 1000
  de     -- scipy differential_evolution over 7 continuous variables floored to catalogue
            indices; objective = mass if feasible, else 1,074 t + mass + 1,074 t x min(util_max - 1, 10) (any infeasible
            design scores worse than the heaviest feasible one); popsize 15, maxiter 30, seed 1
All solves go through `jacket_eval` (cached, logged to logs/jacket_solves.jsonl, 4 workers).
Outputs: results/phase7_<method>.csv, summary in logs/phase7_3_baselines.txt (via Tee).
"""
import csv, sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.fea import jacket as JK, jacket_eval as EV

W_PEN = 1074.4e3       # kg: heaviest catalogue design (D60c catalogue)


def obj(r):
    """Feasible: mass. Infeasible: always worse than the heaviest feasible design, graded by the
    overstress (capped at 10x so a buckling blow-up does not dominate the population)."""
    if r["feasible"]:
        return r["mass"]
    return W_PEN + r["mass"] + W_PEN * min(r["util_max"] - 1.0, 10.0)


def write(name, rows):
    with open(f"results/phase7_{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def area(g, i):
    return JK.tube_props(*JK.GROUP_CAT[g][i])[0]


def fsd():
    idx = [7] * 7; hist = []
    for it in range(30):
        r = EV.evaluate(idx, "fsd")
        hist.append({"step": it, "phase": "resize", "idx": str(idx), "mass_t": r["mass"] / 1e3, "util_max": r["util_max"], "feasible": r["feasible"]})
        new = []
        for g in range(7):
            need = area(g, idx[g]) * r["group_util"][g] / 0.95
            new.append(next((i for i in range(8) if area(g, i) >= need), 7))
        if new == idx or any(h["idx"] == str(new) for h in hist):
            break
        idx = new
    # make feasible if the resize stopped infeasible: grow the worst group
    r = EV.evaluate(idx, "fsd")
    while not r["feasible"]:
        g = int(np.argmax(r["group_util"])); idx[g] = min(7, idx[g] + 1)
        r = EV.evaluate(idx, "fsd")
        hist.append({"step": len(hist), "phase": "repair", "idx": str(idx), "mass_t": r["mass"] / 1e3, "util_max": r["util_max"], "feasible": r["feasible"]})
    while True:                                   # discrete local descent
        cands = [idx[:g] + [idx[g] - 1] + idx[g + 1:] for g in range(7) if idx[g] > 0]
        rs = EV.evaluate_many(cands, tag="fsd-descent")
        feas = [(c, x) for c, x in zip(cands, rs) if x["feasible"]]
        if not feas:
            break
        idx, r = min(feas, key=lambda cx: cx[1]["mass"])
        hist.append({"step": len(hist), "phase": "descent", "idx": str(idx), "mass_t": r["mass"] / 1e3, "util_max": r["util_max"], "feasible": True})
    write("fsd", hist)
    return idx, r


def random_pool(n=2000, seed=7):
    rng = np.random.default_rng(seed)
    designs = rng.integers(0, 8, size=(n, 7)).tolist()
    rs = EV.evaluate_many(designs, tag="random")
    write("random_pool", [{"k": k, "idx": str(d), "mass_t": r["mass"] / 1e3, "util_max": r["util_max"], "feasible": r["feasible"]}
                          for k, (d, r) in enumerate(zip(designs, rs))])
    masses = np.array([r["mass"] if r["feasible"] else np.inf for r in rs])
    print(f"random pool: {n} designs, {np.isfinite(masses).sum()} feasible ({100 * np.isfinite(masses).mean():.1f} %), best {masses.min() / 1e3:.1f} t")
    boot = np.random.default_rng(1)
    for budget in (50, 200, 1000):
        best = [masses[boot.choice(n, budget, replace=False)].min() for _ in range(500)]
        best = np.array(best) / 1e3
        fin = best[np.isfinite(best)]
        print(f"  random search, budget {budget:4d}: median best {np.median(fin):.1f} t (10-90 %: {np.percentile(fin, 10):.1f}-{np.percentile(fin, 90):.1f}), "
              f"no feasible found in {100 * np.mean(~np.isfinite(best)):.0f} % of runs")
    k = int(np.argmin(masses))
    return designs[k], rs[k]


def de():
    from scipy.optimize import differential_evolution
    hist = []

    def f_batch(X):                               # X: (7, S) -> (S,)   (vectorized=True)
        designs = np.clip(np.floor(X.T), 0, 7).astype(int).tolist()
        rs = EV.evaluate_many(designs, tag="de")
        out = []
        for d, r in zip(designs, rs):
            hist.append({"eval": len(hist), "idx": str(d), "mass_t": r["mass"] / 1e3, "util_max": r["util_max"], "feasible": r["feasible"], "obj_t": obj(r) / 1e3})
            out.append(obj(r) / 1e3)
        return np.array(out)

    res = differential_evolution(f_batch, [(0, 7.999)] * 7, popsize=15, maxiter=30, seed=1, tol=0,
                                 polish=False, vectorized=True, updating="deferred")
    idx = np.clip(np.floor(res.x), 0, 7).astype(int).tolist()
    write("de", hist)
    print(f"DE: {len(hist)} objective evaluations, {res.nit} generations")
    return idx, EV.evaluate(idx)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter(); n0 = len(EV.cached())
    out = {}
    if what in ("fsd", "all"):
        out["resize + descent"] = fsd()
    if what in ("random", "all"):
        out["random pool best"] = random_pool()
    if what in ("de", "all"):
        out["scipy DE"] = de()
    print(f"\nreal CalculiX solves this run: {len(EV.cached()) - n0}, ledger total {len(EV.cached())}, {(time.perf_counter() - t0) / 60:.1f} min")
    oc4 = EV.evaluate(JK.OC4_LIKE)
    print(f"OC4-like reference {JK.OC4_LIKE}: {oc4['mass'] / 1e3:.1f} t, util {oc4['util_max']:.3f}")
    for k, (idx, r) in out.items():
        print(f"{k:18s} {idx}  {r['mass'] / 1e3:7.1f} t  util_max {r['util_max']:.3f}  feasible {r['feasible']}  groups {np.round(r['group_util'], 2).tolist()}")
    feas = [(r["mass"], k, idx) for k, (idx, r) in out.items() if r["feasible"]]
    if feas:
        m, k, idx = min(feas)
        print(f"\nBEST-KNOWN (this run): {m / 1e3:.1f} t from {k}, {idx}")
