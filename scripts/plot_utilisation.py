"""Utilisation charts from the U1 (CalculiX) results.

usage: uv run python scripts/plot_utilisation.py

1. results/phase7_jacket_utilisation.png -- front elevation (looking along +x, rotor facing the
   viewer) of the best-known design; jacket members coloured by utilisation (max over the 4 load
   steps), single-hue blue sequential ramp; tower + rotor in neutral grey (fixed, not sized).
2. results/phase7_group_utilisation.png -- the 7 group utilisations, OC4-like vs best-known,
   horizontal bars against the u = 1 limit, direct labels.
These are U1 results (cross-checked against the numpy frame), unlike the PrePoMax B32R view.
"""
import sys
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from flyfea.fea import jacket as JK, ccx_jacket as CJ

BEST = [4, 2, 0, 4, 3, 2, 0]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
S1, S2 = "#2a78d6", "#eb6834"                       # categorical slots 1, 2 (validated)
SEQ = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]   # ramp 150..700
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

m = CJ.mesh()
rb, ro = CJ.solve_idx(BEST), CJ.solve_idx(JK.OC4_LIKE)

# ---- 1. elevation -----------------------------------------------------------------------------
cmap = LinearSegmentedColormap.from_list("util", SEQ)
norm = Normalize(0, 1)
fig, (ax0, ax) = plt.subplots(1, 2, figsize=(9.6, 9.0), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.08})
segs_j, cols_j, segs_f = [], [], []
for mi, mem in enumerate(m.members):
    p, q = m.nodes[mem.n1], m.nodes[mem.n2]
    seg = [(p[1], p[2]), (q[1], q[2])]               # project on the y-z plane (view along x)
    if mem.group >= 0:
        # front face only (x > 0 side) plus the legs there, to keep the X pattern readable
        if min(p[0], q[0]) > 0.5:
            segs_j.append(seg); cols_j.append(rb.util[mi])
    else:
        segs_f.append(seg)
order = np.argsort(cols_j)
for a, lw_j, lw_f in ((ax0, 1.8, 1.3), (ax, 3.2, 1.6)):
    a.set_facecolor(SURFACE)
    a.add_collection(LineCollection(segs_f, colors="#c9c8c3", linewidths=lw_f, capstyle="round", zorder=1))
    a.add_collection(LineCollection([segs_j[i] for i in order], colors=cmap(norm(np.array(cols_j)[order])),
                                    linewidths=lw_j, capstyle="round", zorder=3))
    a.axhline(0, color=S1, lw=1, alpha=0.35, zorder=0)
    a.axhline(-50, color=MUTED, lw=1, zorder=0)
    a.set_aspect("equal")
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
# context panel: whole turbine
ax0.set_xlim(-66, 66); ax0.set_ylim(-56, 158)
ax0.set_ylabel("elevation (m)"); ax0.set_xlabel("m")
ax0.text(-63, 2, "sea level", color=INK2, fontsize=8); ax0.text(-63, -48, "seabed", color=INK2, fontsize=8)
ax0.annotate("tower + rotor:\nfixed, not sized", xy=(0, 55), xytext=(8, 30), color=INK2, fontsize=8.5,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax0.add_patch(plt.Rectangle((-9, -53), 18, 74, fill=False, ec=INK2, lw=0.8, ls=(0, (3, 2)), zorder=4))
ax0.set_title("Whole turbine (NREL 5 MW, 50 m water)", loc="left", fontsize=9.5, color=INK2)
# zoom panel: the jacket
ax.set_xlim(-8, 11); ax.set_ylim(-53, 21)
ax.set_xlabel("m")
ax.text(6.4, 0.6, "sea level", color=INK2, fontsize=8.5); ax.text(6.6, -49.4, "seabed", color=INK2, fontsize=8.5)
ax.set_title("The jacket (designed part), front face", loc="left", fontsize=9.5, color=INK2)
fig.suptitle("Where the steel works hardest", x=0.04, ha="left", fontsize=15, fontweight="bold")
fig.text(0.04, 0.925, f"Optimum jacket, {rb.mass / 1e3:.0f} t. Each member coloured by utilisation (1.0 = at the design limit), "
         "worst of 4 load cases\n(operating + 50-year storm, face-on + diagonal). CalculiX U1 beam results, cross-checked "
         "with an independent solver.", fontsize=9, color=INK2, va="top")
cax = fig.add_axes([0.905, 0.25, 0.016, 0.42])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.set_label("utilisation", color=INK2); cb.outline.set_visible(False)
fig.subplots_adjust(left=0.08, right=0.86, bottom=0.07, top=0.84, wspace=0.12)
fig.savefig("results/phase7_jacket_utilisation.png", dpi=200, facecolor=SURFACE)

# ---- 2. group bars ----------------------------------------------------------------------------
names = ["Legs, lower", "Legs, upper", "Mud braces", "X-braces bay 1", "X-braces bay 2", "X-braces bay 3", "X-braces bay 4"]
fig, ax = plt.subplots(figsize=(8, 5.8), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
y = np.arange(len(names))[::-1]
h = 0.36
for vals, off, col, lab in ((ro.group_util, h / 2 + 0.02, S2, f"OC4-like sizing, {ro.mass / 1e3:.0f} t"),
                            (rb.group_util, -h / 2 - 0.02, S1, f"Optimum design, {rb.mass / 1e3:.0f} t")):
    ax.barh(y + off, vals, height=h, color=col, label=lab, zorder=3)
    for yy, v in zip(y + off, vals):
        ax.text(v + 0.012, yy, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
ax.axvline(1.0, color=INK, lw=1.2, zorder=4)
ax.text(1.0, len(names) - 0.35, " design limit", color=INK, fontsize=8.5, va="bottom")
ax.set_yticks(y); ax.set_yticklabels(names)
ax.set_xlim(0, 1.15); ax.set_xlabel("utilisation (worst member in group, worst of 4 load cases)")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=9)
fig.suptitle("Half the steel, every group working harder", x=0.02, ha="left", fontsize=14, fontweight="bold")
ax.set_title("Same jacket, same loads: the global optimum (the lightest passing design; every lighter one fails)\n"
             "vs an OC4-like sizing. Bars stop below 1.0: every member passes.", loc="left", fontsize=9, color=INK2)
fig.tight_layout()
fig.savefig("results/phase7_group_utilisation.png", dpi=200, facecolor=SURFACE)
print("wrote results/phase7_jacket_utilisation.png, results/phase7_group_utilisation.png")
print("best", np.round(rb.group_util, 3), rb.mass, " oc4", np.round(ro.group_util, 3), ro.mass)
