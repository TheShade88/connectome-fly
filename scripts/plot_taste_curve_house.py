"""Figure: the fly's taste response, in the house style.

usage: python scripts/plot_taste_curve_house.py   -> docs/figures/taste_curve.png

Left: MN9 rate against sugar-neuron drive, 5 seeds (mean and range), with the band the jacket mapping
uses (30-80 Hz) and the band of the first mapping that failed (110-125 Hz).
Right: MN9 against bitter-neuron drive at sugar 150 Hz (response-surface sweep), the veto.
Style: house.mplstyle, IBM Plex Sans, sugar (the response the optimiser uses) in sea, bitter (overstress) in signal.
"""
import csv
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

plt.style.use(str(Path(__file__).resolve().parent / "house.mplstyle"))
# IBM Plex Sans is used if its .ttf files are in the folder named by PLEX_FONT_DIR; otherwise the fallbacks below.
for _w in ("Regular", "SemiBold"):
    _f = Path(os.environ.get("PLEX_FONT_DIR", "fonts")) / f"IBMPlexSans-{_w}.ttf"
    if _f.exists():
        fm.fontManager.addfont(str(_f))
plt.rcParams["font.family"] = ["IBM Plex Sans", "Segoe UI", "DejaVu Sans"]
SEA, SIGNAL, GREY, INK, INK2 = "#00897B", "#D9540F", "#7D8986", "#14211F", "#56625F"

rows = list(csv.DictReader(open("results/phase7_sugar_curve.csv")))
s = np.array([float(r["sugar_hz"]) for r in rows])
M = np.array([[float(r[k]) for k in r if k.startswith("seed_")] for r in rows])
sw = [r for r in csv.DictReader(open("results/phase2_sweep.csv")) if r["kind"] == "bitter_sweep"]
b = np.array([float(r["bitter_hz"]) for r in sw]); mb = np.array([float(r["mn9_r"]) for r in sw])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 5.0), sharey=True, gridspec_kw={"wspace": 0.10})
a1.axvspan(30, 80, color=SEA, alpha=0.08, lw=0)
a1.axvspan(110, 125, color=GREY, alpha=0.12, lw=0)
a1.fill_between(s, M.min(axis=1), M.max(axis=1), color=SEA, alpha=0.18, lw=0)
a1.plot(s, M.mean(axis=1), color=SEA, lw=2, marker="o", ms=4.5, markeredgecolor="#FBFCFB", markeredgewidth=1)
a1.text(55, 8, "Used for sizing:\nsteep and reliable", ha="center", fontsize=9, color=INK2)
a1.text(117.5, 8, "First attempt:\ntoo flat", ha="center", fontsize=9, color=INK2)
a1.set_xlabel("Sugar neurons driven at (Hz)"); a1.set_ylabel("MN9 feeding neuron rate (Hz)")
a1.set_title("Sweet: more sugar, more feeding, then saturation\n5 random seeds, mean and range", fontsize=9.5)
a1.set_xlim(25, 135); a1.set_ylim(0, 165)
a2.plot(b, mb, color=SIGNAL, lw=2, marker="o", ms=4.5, markeredgecolor="#FBFCFB", markeredgewidth=1)
a2.annotate("Any overstressed member: every taste\ngets 200 Hz bitter, so MN9 ≈ 0 and\nthe design is rejected",
            xy=(200, 1), xytext=(88, 100), fontsize=9, color=INK2,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkB=4))
a2.set_xlabel("Bitter neurons driven at (Hz), sugar held at 150 Hz")
a2.set_title("Bitter: a graded veto that silences feeding\n ", fontsize=9.5)
a2.set_xlim(-5, 210)
a2.tick_params(axis="y", left=False)
fig.subplots_adjust(left=0.085, right=0.98, bottom=0.12, top=0.76)
X0 = 0.015
fig.text(X0, 0.965, "The fly's feeding neuron rises with sugar and is silenced by bitter", fontsize=14,
         fontweight="semibold", color=INK, va="top")
fig.text(X0, 0.895, "MN9 firing rate in the female brain model (FlyWire). This response is the only thing the optimiser borrows from the fly.",
         fontsize=9.5, color=INK2, va="top")
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/taste_curve.png")
print("wrote docs/figures/taste_curve.png")
