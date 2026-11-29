"""Ablation chart in the house style.

usage: python scripts/plot_ablation_house.py   -> docs/figures/ablation.png
(results/phase8_ablation_table.csv was written by an earlier version of this chart and is not rewritten)

Success = the design HELD at the budget passes every check and is within 1 % of the optimum (truss,
96.9 kg) or best-known design (jacket, 339.3 t). Truss at 40 iterations, jacket at 80.
Style: house.mplstyle, IBM Plex Sans; guided proposals in sea, blind proposals in grey, direct labels.
"""
import csv
import glob
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

OPT = {"truss": 96.9497, "jacket": 339.249}
ARMS = ["A1 real fly", "A2 surrogate", "A3 noisy surrogate", "A4 linear", "A5 shuffled connectome"]


def held(trace_rows, budget):
    out = {}
    for r in trace_rows:
        if int(r["iter"]) == budget:
            out[int(r["start"])] = (float(r["mass"]), r["feasible"] in ("True", True))
    return out


def surrogate_traces(struct):
    data = {}
    for f in glob.glob(f"results/phase8_ablation_{struct}*_traces.csv"):
        for r in csv.DictReader(open(f)):
            if "cur_feasible" not in r:
                continue
            data.setdefault((r["arm"], r["proposals"]), []).append(
                {"start": r["start"], "iter": r["iter"], "mass": r["cur_mass"], "feasible": r["cur_feasible"]})
    return data


def fly_traces():
    d = {}
    for f, key in (("results/phase4b_greedy_ms_informed.csv", ("truss", "guided")), ("results/phase4b_greedy_ms_uniform.csv", ("truss", "blind"))):
        if Path(f).exists():
            d[key] = [{"start": r["start"], "iter": r["iter"], "mass": r["cur_mass_after"], "feasible": r["cur_feasible"]} for r in csv.DictReader(open(f))]
    rows = [{"start": r["start"], "iter": r["iter"], "mass": r["cur_mass_t"], "feasible": r["cur_feasible"]} for r in csv.DictReader(open("results/phase7_fly_jacket.csv"))]
    if Path("results/phase7_fly_jacket_continue.csv").exists():
        rows += [{"start": r["start"], "iter": str(int(r["iter"]) + 40), "mass": r["cur_mass_t"], "feasible": r["cur_feasible"]}
                 for r in csv.DictReader(open("results/phase7_fly_jacket_continue.csv"))]
        last = {r["start"]: r for r in rows if r["iter"] == "40" and r["start"] in ("2", "3")}
        rows += [dict(last[s], iter=str(i)) for s in last for i in range(41, 81)]
    d[("jacket", "guided")] = rows
    parts = [f for f in ("results/phase8_fly_blind_jacket_part1.csv", "results/phase8_fly_blind_jacket_part2.csv") if Path(f).exists()]
    if parts:
        rows = []
        for j, f in enumerate(parts):
            rows += [{"start": r["start"], "iter": str(int(r["iter"]) + 40 * j), "mass": r["cur_mass_t"], "feasible": r["cur_feasible"]} for r in csv.DictReader(open(f))]
        d[("jacket", "blind")] = rows
    return d


table = []
fly = fly_traces()
for struct in ("truss", "jacket"):
    sur = surrogate_traces(struct)
    for arm in ARMS:
        for props in ("guided", "blind"):
            tr = fly.get((struct, props)) if arm.startswith("A1") else sur.get((arm, props))
            if not tr:
                continue
            for budget in (40, 80):
                h = held(tr, budget)
                if not h:
                    continue
                ok = sum(1 for m, f in h.values() if f and m <= 1.01 * OPT[struct])
                table.append({"structure": struct, "judge": arm, "proposals": props, "iterations": budget,
                              "n": len(h), "success": ok, "success_pct": round(100 * ok / len(h))})

# ---- chart ---------------------------------------------------------------------------------------
plt.style.use(str(Path(__file__).resolve().parent / "house.mplstyle"))
# IBM Plex Sans is used if its .ttf files are in the folder named by PLEX_FONT_DIR; otherwise the fallbacks below.
for _w in ("Regular", "SemiBold"):
    _f = Path(os.environ.get("PLEX_FONT_DIR", "fonts")) / f"IBMPlexSans-{_w}.ttf"
    if _f.exists():
        fm.fontManager.addfont(str(_f))
plt.rcParams["font.family"] = ["IBM Plex Sans", "Segoe UI", "DejaVu Sans"]
SEA, GREY, INK, INK2 = "#00897B", "#7D8986", "#14211F", "#56625F"

fig, axes = plt.subplots(1, 2, figsize=(9, 5.4), sharey=True, gridspec_kw={"wspace": 0.08})
labels = ["Real fly", "Fly-shaped curve,\nno noise", "Fly-shaped curve\nwith the fly's noise", "Straight-line\nscore", "Shuffled-wiring\nfly"]
BUDGET = {"truss": 40, "jacket": 80}
for ax, struct in zip(axes, ("truss", "jacket")):
    y = np.arange(len(ARMS))[::-1]
    for off, props, col in ((0.19, "guided", SEA), (-0.19, "blind", GREY)):
        vals, ns = [], []
        for arm in ARMS:
            t = [r for r in table if r["structure"] == struct and r["judge"] == arm and r["proposals"] == props and r["iterations"] == BUDGET[struct]]
            vals.append(t[0]["success_pct"] if t else np.nan); ns.append(f"{t[0]['success']}/{t[0]['n']}" if t else "n/a")
        v0 = np.nan_to_num(vals)
        ax.barh(y + off, np.where(v0 > 0, v0, 0), height=0.34, color=col, zorder=3)
        for k, (yy, v, n) in enumerate(zip(y + off, vals, ns)):
            txt = n if not (k == 0 and struct == "truss") else f"{n} {props}"
            ax.text((0 if np.isnan(v) else v) + 1.5, yy, txt, va="center", fontsize=9, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 118); ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Runs that succeeded (%)")
    ax.set_title({"truss": "Truss: 4,096 designs, true optimum,\n40 iterations",
                  "jacket": "Jacket: 2.1 million designs, global optimum,\n80 iterations"}[struct], fontsize=9.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.grid(False)
fig.subplots_adjust(left=0.19, right=0.98, bottom=0.12, top=0.74)
X0 = 0.015
fig.text(X0, 0.965, "Guided proposals matter more than the judge", fontsize=14, fontweight="semibold", color=INK, va="top")
fig.text(X0, 0.905, "Same search with the judge swapped. A run succeeds if it reaches the optimum and passes every check. Real fly:\n"
         "4 starts; other judges: 20 starts. With shuffled wiring the brain goes silent, so every proposal is accepted.",
         fontsize=9.5, color=INK2, va="top", linespacing=1.3)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/ablation.png")
for t in table:
    if t["iterations"] == BUDGET[t["structure"]]:
        print(t["structure"], t["judge"], t["proposals"], f"{t['success']}/{t['n']}")
print("wrote docs/figures/ablation.png")
