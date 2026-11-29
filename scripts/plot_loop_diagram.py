"""Figure: the design loop, one picture for the posts.  -> docs/figures/loop_diagram.png

usage: python scripts/plot_loop_diagram.py
"""
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parents[1])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
FILL_ENG, FILL_FLY, EDGE_FLY = "#f0efec", "#cde2fb", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})

fig, ax = plt.subplots(figsize=(11, 5.4), facecolor=SURFACE)
ax.set_facecolor(SURFACE); ax.set_xlim(0, 11); ax.set_ylim(0, 5.4); ax.axis("off")

boxes = {  # name: (x, y, w, h, title, body, fly?)
    "prop": (0.3, 3.0, 2.4, 1.5, "1  Propose", "Python changes one\ngroup of tubes by\none size", False),
    "fea":  (3.1, 3.0, 2.4, 1.5, "2  Analyse", "CalculiX: how hard\nis each member\nworking? (u = 0-1+)", False),
    "taste": (5.9, 3.0, 2.4, 1.5, "3  Translate", "u -> sugar rate\nany u > 1 -> bitter\n(one taste per group)", False),
    "fly":  (5.9, 0.5, 4.8, 1.9, "4  The fly decides", "139,248 simulated neurons (FlyWire wiring).\nSugar and bitter taste neurons fire;\nthe 'feed' motor neuron MN9 answers.\nMore MN9 = tastier design.", True),
    "keep": (0.3, 0.5, 4.9, 1.9, "5  Keep the tastier design", "Old design vs proposal, same random seed.\nKeep the proposal if the fly likes it at least as much.\nRepeat. The fly never sees weight.", False),
}
for name, (x, y, w, h, t, body, fly) in boxes.items():
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL_FLY if fly else FILL_ENG, ec=EDGE_FLY if fly else MUTED, lw=1.6 if fly else 1.0))
    ax.text(x + 0.15, y + h - 0.22, t, fontsize=11, fontweight="bold", va="top")
    ax.text(x + 0.15, y + h - 0.62, body, fontsize=9.3, color=INK2, va="top", linespacing=1.35)


def arrow(a, b, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=INK2,
                                 connectionstyle=f"arc3,rad={rad}"))


arrow((2.75, 3.75), (3.05, 3.75)); arrow((5.55, 3.75), (5.85, 3.75))
arrow((8.35, 3.75), (9.3, 3.75)); ax.plot([9.3, 9.3], [3.75, 2.45], color=INK2, lw=1.4)
arrow((9.3, 2.6), (9.3, 2.45))
arrow((5.85, 1.45), (5.25, 1.45))
arrow((1.5, 2.45), (1.5, 2.95))
ax.text(9.45, 3.1, "7 tastes\n(one per group)", fontsize=8.5, color=INK2)
fig.suptitle("How a fruit fly's taste circuit sizes a steel structure", x=0.03, ha="left", fontsize=14, fontweight="bold")
fig.text(0.03, 0.88, "Engineering software (grey) proposes and analyses; the simulated fly brain (blue) only says which design tastes better.",
         fontsize=9.5, color=INK2)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/loop_diagram.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
print("wrote docs/figures/loop_diagram.png")
