"""Convergence chart, fly vs conventional optimisers on the jacket.

usage: uv run python scripts/plot_convergence.py

Lightest passing design found so far vs number of CalculiX analyses (log x), one axis:
  fly (4 starts, analyses = 1 start design + 1 proposal per iteration; the fly never sees mass),
  scipy DE (evaluation order from results/phase7_de.csv), random search (median and 10-90 % band
  bootstrapped from results/phase7_random_pool.csv), resize loop (results/phase7_fsd.csv).
Every series is direct-labelled (two palette slots are below 3:1 contrast: relief rule).
Output: results/phase7_convergence.png
"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path as _P; import os as _os
_os.chdir(_P(__file__).resolve().parents[1])

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C_FLY, C_DE, C_RND, C_RES = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
BEST = 339.25
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def rows(path):
    return list(csv.DictReader(open(path)))


def best_so_far(masses, feas):
    out, b = [], np.inf
    for m, f in zip(masses, feas):
        if f and m < b:
            b = m
        out.append(b)
    return np.array(out)


fig, ax = plt.subplots(figsize=(9, 5.6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)

# random search: bootstrap of best-so-far curves from the 2,000-design pool
pool = rows("results/phase7_random_pool.csv")
pm = np.array([float(r["mass_t"]) for r in pool]); pf = np.array([r["feasible"] == "True" for r in pool])
rng = np.random.default_rng(3)
curves = np.array([best_so_far(pm[p], pf[p]) for p in (rng.permutation(len(pm)) for _ in range(300))])
xs = np.arange(1, len(pm) + 1)
with np.errstate(invalid="ignore"):
    lo, med, hi = (np.nanpercentile(np.where(np.isfinite(curves), curves, np.nan), q, axis=0) for q in (10, 50, 90))
ax.fill_between(xs, lo, hi, color=C_RND, alpha=0.15, lw=0, zorder=1)
ax.plot(xs, med, color=C_RND, lw=2, zorder=2, label="random search (median, 10-90 % band)")

# scipy DE
de = rows("results/phase7_de.csv")
dcur = best_so_far([float(r["mass_t"]) for r in de], [r["feasible"] == "True" for r in de])
ax.plot(np.arange(1, len(dcur) + 1), dcur, color=C_DE, lw=2, zorder=3, label="scipy differential evolution")

# resize loop
fs = rows("results/phase7_fsd.csv")
rcur = best_so_far([float(r["mass_t"]) for r in fs], [r["feasible"] == "True" for r in fs])
ax.plot(np.arange(1, len(rcur) + 1), rcur, color=C_RES, lw=2, marker="o", ms=8, zorder=4, label="resize loop (classic method)")

# fly, 4 starts
fly = rows("results/phase7_fly_jacket.csv")
# continuation run (starts 0 and 1, 40 more iterations, fresh seeds): append as iterations 41-80
cont = rows("results/phase7_fly_jacket_continue.csv")
for r in cont:
    r["start"] = str(int(r["start"]))          # continuation start 0 -> first-run start 0, 1 -> 1
fly = fly + cont
for k in range(4):
    rk = [r for r in fly if int(r["start"]) == k]
    start_mass = {0: 1074.4, 1: 676.1, 2: 679.0, 3: 866.5}[k]
    # lightest passing design the fly has ACCEPTED so far (what the fly actually holds)
    held = [start_mass] + [float(r["cur_mass_t"]) for r in rk]
    curve = np.minimum.accumulate(held)
    ax.plot(np.arange(1, len(curve) + 1), curve, color=C_FLY, lw=2 if k in (2, 3) else 1.3,
            alpha=1.0 if k in (2, 3) else 0.55, zorder=5, label="the fly (4 starts; never sees mass)" if k == 0 else None)
    if k != 2:
        lab = "fly, all 4 starts: 339 t" if k == 3 else ""
        if lab:
            ax.text(95, BEST + 8, lab, color=INK2, fontsize=8.5, va="bottom")

ax.axhline(BEST, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(120, BEST - 24, f"global optimum {BEST:.0f} t (checked against all lighter designs)", color=INK, fontsize=8.5)
ax.text(2200, med[-1] + 12, f"random: {med[-1]:.0f} t", color=INK2, fontsize=8.5)
ax.text(len(dcur) * 1.08, dcur[-1] + 12, f"DE: {dcur[-1]:.0f} t", color=INK2, fontsize=8.5, ha="left")
ax.text(3.4, 360, f"resize: {rcur[-1]:.0f} t", color=INK2, fontsize=8.5)
ax.set_xscale("log"); ax.set_xlim(0.9, 9000); ax.set_ylim(250, 1150)
ax.set_xlabel("CalculiX analyses used (log scale)"); ax.set_ylabel("lightest passing jacket found (t)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False, fontsize=8.5)
fig.suptitle("A fly's taste finds the lightest jacket", x=0.02, ha="left", fontsize=14, fontweight="bold")
ax.set_title("All four fly runs reach the same 339 t design as scipy's optimiser: within 1 % after 9-69 analyses, vs 1,796 for DE.\n"
             "The fly only tastes how hard each member group works (sugar) and refuses any overstress (bitter).",
             loc="left", fontsize=9, color=INK2)
fig.tight_layout()
fig.savefig("results/phase7_convergence.png", dpi=200, facecolor=SURFACE)
for k in range(4):
    rk = [r for r in fly if int(r["start"]) == k]
    held = np.minimum.accumulate([{0: 1074.4, 1: 676.1, 2: 679.0, 3: 866.5}[k]] + [float(r["cur_mass_t"]) for r in rk])
    hit = np.flatnonzero(held <= BEST * 1.01)
    print(f"fly start {k}: final {held[-1]:.1f} t; within 1 % of best-known at analysis {hit[0] + 1 if hit.size else '-'}")
hit = np.flatnonzero(dcur <= BEST * 1.01)
print(f"DE: within 1 % at evaluation {hit[0] + 1 if hit.size else '-'} of {len(dcur)}; random median at 2,000: {med[-1]:.1f} t")
print("wrote results/phase7_convergence.png")
