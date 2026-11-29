"""A visual of the fly brain firing during one taste poke (FlyWire or MaleCNS).

Two paired pokes on the same seed, every spike of every neuron recorded:
  compliant    sugar at u = 1 of the jacket mapping (FlyWire v5: 80 Hz; MaleCNS v6: 120 Hz)
  overstressed the same + bitter 200 Hz (global bitter)

Each neuron is drawn at its position, front view; it glows when it spikes and fades (15 ms).
  FlyWire: annotation pos_x/y/z (a point on the neuron).
  MaleCNS: soma location (85 % of neurons); neurons without a soma in the volume (sensory
           neurons, incl. the taste neurons) are drawn next to the soma of their strongest partner
           (a real contact; a centroid put brain-and-cord neurons in the empty neck gap).

  python scripts/brain_visual.py simulate [malecns]  -> results/brain_spikes[_malecns].npz
  python scripts/brain_visual.py render [malecns]    -> results/brain_firing[_malecns].gif, _still.png
  python scripts/brain_visual.py positions malecns   -> recompute positions in the saved npz (no pokes)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONNECTOME = sys.argv[2] if len(sys.argv) > 2 else "flywire"
SFX = "" if CONNECTOME == "flywire" else f"_{CONNECTOME}"
SPIKES = ROOT / "results" / f"brain_spikes{SFX}.npz"
GIF = ROOT / "results" / f"brain_firing{SFX}.gif"
STILL = ROOT / "results" / f"brain_firing{SFX}_still.png"
LOG = ROOT / "logs" / f"fly_calls_v1_visual{SFX}.jsonl"
SEED = 9100
S1 = 120.0 if CONNECTOME == "malecns" else 80.0     # sugar at u = 1 (v6 / v5)
SCENARIOS = [
    ("compliant", "Compliant design", {"sugar": S1}),
    ("overstressed", "Same design, overstressed", {"sugar": S1, "bitter": 200.0}),
]
LABEL = {"flywire": "FlyWire connectome, 139,248 neurons",
         "malecns": "MaleCNS connectome (male brain + nerve cord), 164,587 neurons"}[CONNECTOME]

# dark surface, reference palette dark steps: blue, orange, aqua = slots 1-3
BG = "#1a1a19"
INK = "#ffffff"
INK2 = "#c3c2b7"
C_OTHER = "#3987e5"
C_BITTER = "#d95926"
C_SUGAR = "#199e70"
TAU_MS = 15.0
FRAME_MS = 10.0


def simulate() -> None:
    from flypoke import sim as S
    import pandas as pd
    from flyfea.brain.fly import DEFAULT_DATA_DIR, FlyJudge

    judge = FlyJudge(log_path=LOG, connectome=CONNECTOME)
    net = judge.net
    out = {}
    for key, _, drive in SCENARIOS:
        stimuli = [S.Stimulus(judge.channels[k], hz) for k, hz in drive.items()]
        t0 = time.perf_counter()
        rec = S.run(net, stimuli, S.Params(t_run=1000.0), n_trials=1, seed=SEED)
        wall = time.perf_counter() - t0
        r = rec.rates(net.n)
        out[f"{key}_t"] = rec.times.astype(np.float32)
        out[f"{key}_i"] = rec.ids.astype(np.int32)
        n_active = int((r > 0).sum())
        print(f"{key:13s} drive={drive} seed={SEED}: MN9 R {r[judge.mn9[0]]:.0f} Hz, L {r[judge.mn9[1]]:.0f} Hz; "
              f"{len(rec.ids):,} spikes, {n_active:,} neurons fired; {wall:.1f} s")
        row = {"t": time.time(), "tag": f"v1_visual_{key}", "sugar_hz": drive.get("sugar", 0.0),
               "bitter_hz": drive.get("bitter", 0.0), "drive": drive, "trials": 1, "t_run_ms": 1000.0,
               "seed": SEED, "connectome": CONNECTOME, "mn9_r": float(r[judge.mn9[0]]), "mn9_l": float(r[judge.mn9[1]]),
               "n_spikes": int(len(rec.ids)), "n_active": n_active, "wall_s": round(wall, 2)}
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    if CONNECTOME == "malecns":
        pos = _malecns_positions(net)
    else:
        # flypoke drops pos_*; the annotation TSV has them (x, y in 4 nm voxels, z in 40 nm sections)
        p = pd.read_csv(DEFAULT_DATA_DIR / "Supplemental_file1_neuron_annotations.tsv", sep="	",
                        usecols=["root_id", "pos_x", "pos_y", "pos_z"], dtype={"root_id": "int64"})
        p = p.drop_duplicates("root_id").set_index("root_id").reindex(net.neurons["root_id"].to_numpy())
        pos = np.c_[p["pos_x"] * 4e-3, p["pos_y"] * 4e-3, p["pos_z"] * 40e-3]  # um
    role = np.zeros(net.n, dtype=np.int8)        # 0 other, 1 sugar GRN, 2 bitter GRN, 3 MN9
    role[judge.sugar] = 1
    role[judge.bitter] = 2
    role[judge.mn9] = 3
    readout = judge.mn9[1] if judge.readout == "left" else judge.mn9[0]
    np.savez_compressed(SPIKES, pos=pos.astype(np.float32), role=role, mn9=judge.mn9, readout=readout, seed=SEED, **out)
    print(f"saved {SPIKES.relative_to(ROOT)}")


def _malecns_positions(net) -> np.ndarray:
    """Soma location (8 nm voxels -> um); soma-less neurons next to the soma of their strongest partner
    (in- or out-going, FlyWire-equivalent counts), with a fixed 4 um jitter so they do not stack."""
    import pandas as pd
    import scipy.sparse as sp
    from flyfea.brain import malecns
    a = pd.read_feather(malecns.MCNS_DIR / malecns.ANN, columns=["bodyId", "somaLocation", "tosomaLocation"])
    a = a.set_index("bodyId").reindex(net.neurons["root_id"].to_numpy())
    loc = a["somaLocation"].where(a["somaLocation"].notna(), a["tosomaLocation"])
    pos = np.full((net.n, 3), np.nan)
    has = loc.notna().to_numpy()
    pos[has] = np.stack(loc[has].to_numpy()).astype(float) * 8e-3
    A = abs(net.W) + abs(net.W).T                       # undirected synapse weights
    A = sp.csr_matrix(A)
    Ah = A @ sp.diags(has.astype(float))              # only partners that have a soma
    best = np.asarray(Ah.argmax(axis=1)).ravel()
    fill = (~has) & (np.asarray(Ah.max(axis=1).todense()).ravel() > 0)
    jit = np.random.default_rng(0).normal(0, 4.0, (net.n, 3))
    pos[fill] = pos[best[fill]] + jit[fill]
    print(f"positions: soma {has.sum():,}, next to strongest partner {fill.sum():,}, none {(~has & ~fill).sum():,}")
    return pos


def positions() -> None:
    """Recompute the MaleCNS positions in the saved npz (no new pokes)."""
    from flyfea.brain import malecns
    net = malecns.build_network()
    d = dict(np.load(SPIKES))
    d["pos"] = _malecns_positions(net).astype(np.float32)
    np.savez_compressed(SPIKES, **d)
    print(f"updated {SPIKES.relative_to(ROOT)}")


def _glow(t: np.ndarray, i: np.ndarray, n: int, t_now: float) -> np.ndarray:
    """Per-neuron activity trace: sum of exp(-(t_now - t_spike)/tau) over past spikes (last 5 tau)."""
    m = (t <= t_now) & (t > t_now - 5 * TAU_MS)
    return np.bincount(i[m], weights=np.exp(-(t_now - t[m]) / TAU_MS), minlength=n)


def _mn9_rate(t: np.ndarray, i: np.ndarray, mn9: int, t_grid: np.ndarray) -> np.ndarray:
    """MN9 rate in Hz, causal 50 ms boxcar."""
    st = t[i == mn9]
    return np.array([((st <= tg) & (st > tg - 50.0)).sum() / 0.05 for tg in t_grid])


def _shrink_gif(path: Path, colors: int = 128) -> None:
    """Re-encode with one shared palette (alpha-blended halos otherwise defeat GIF compression)."""
    from PIL import Image, ImageSequence
    im = Image.open(path)
    frames = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
    picks = frames[10::15]                      # palette from a strip of frames, so rare colours survive
    strip = Image.new("RGB", (frames[0].width, frames[0].height * (len(picks) + 1)), BG)
    for k, f in enumerate(picks):
        strip.paste(f, (0, k * f.height))
    sw = frames[0].width // 4                  # swatches of the key colours, so they stay exact
    for k, c in enumerate([C_SUGAR, C_BITTER, C_OTHER, INK]):
        strip.paste(c, (k * sw, len(picks) * frames[0].height, (k + 1) * sw, strip.height))
    pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=im.info.get("duration", 100), loop=0, optimize=True)


def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    d = np.load(SPIKES)
    pos, role, mn9 = d["pos"], d["role"], int(d["readout"]) if "readout" in d else int(d["mn9"][0])
    n = len(pos)
    male = CONNECTOME == "malecns"
    x, y = pos[:, 0], pos[:, 2 if male else 1]      # MaleCNS: top view (x-z), brain above, nerve cord below
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)

    # background: density of all neurons, frontal view (y down in EM space -> flip)
    xr = np.percentile(x[ok], [0.2, 99.8]) + np.array([-20, 20])
    yr = np.percentile(y[ok], [0.2, 99.8]) + np.array([-20, 20])
    nb = 400
    H, xe, ye = np.histogram2d(x[ok], y[ok], bins=[nb, max(50, int(nb * np.ptp(yr) / np.ptp(xr)))], range=[xr, yr])
    dens = np.log1p(H.T)
    dens /= dens.max()
    bg_cmap = LinearSegmentedColormap.from_list("bg", [BG, "#5c5b55"])

    role_col = {0: to_rgb(C_OTHER), 1: to_rgb(C_SUGAR), 2: to_rgb(C_BITTER)}
    t_end = 1000.0
    frames = np.arange(FRAME_MS, t_end + 0.1, FRAME_MS)
    t_grid = np.arange(0, t_end + 0.1, 5.0)
    rates = {k: _mn9_rate(d[f"{k}_t"], d[f"{k}_i"], mn9, t_grid) for k, _, _ in SCENARIOS}
    totals = {k: int((d[f"{k}_i"] == mn9).sum()) for k, _, _ in SCENARIOS}

    H_IN = 10.8 if male else 7.2                     # taller frame for the whole CNS
    fig = plt.figure(figsize=(12.8, H_IN), dpi=100, facecolor=BG)
    top = 1 - (1.95 if male else 1.44) / H_IN        # header block (male: two-line subtitle)
    gs = fig.add_gridspec(2, 2, height_ratios=[5.6 if male else 3.2, 1], hspace=0.12, wspace=0.04,
                          left=0.03, right=0.97, top=top, bottom=0.58 / H_IN)
    fig.text(0.03, 1 - 0.36 / H_IN, "A simulated fly brain tasting two truss designs", color=INK, fontsize=17, weight="bold")
    sub = (f"{LABEL}, Shiu et al. LIF model. Each dot is a neuron that just fired, at its real position"
           + ("\n" if male else " ") + ("Top view: brain above, nerve cord below; sensory neurons drawn next to their strongest partner. Slowed 10x."
              if male else "(front view). Slowed 10x."))
    fig.text(0.03, 1 - 0.68 / H_IN, sub, color=INK2, fontsize=10.5, va="top")
    arts = []
    for col, (key, title, drive) in enumerate(SCENARIOS):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(BG)
        ax.imshow(dens, extent=[xr[0], xr[1], yr[1], yr[0]], cmap=bg_cmap, interpolation="bilinear", aspect="equal")
        ax.set_xlim(xr); ax.set_ylim(yr[1], yr[0]); ax.axis("off")
        dr = " + ".join(f"{k} {v:.0f} Hz" for k, v in drive.items())
        ax.set_title(f"{title}\n", color=INK, fontsize=13, loc="left", pad=2)
        ax.text(0.0, 1.0, f"input: {dr}", transform=ax.transAxes, color=INK2, fontsize=10, va="bottom")
        halo = ax.scatter(np.empty(0), np.empty(0), s=1, linewidths=0)
        sc = ax.scatter(np.empty(0), np.empty(0), s=1, linewidths=0)
        ax.scatter([x[mn9]], [y[mn9]], s=160, facecolors="none", edgecolors=INK, linewidths=1.2)
        ax.annotate("MN9 (feeding motor neuron,\nwhite when it fires)", (x[mn9], y[mn9]), xytext=(x[mn9] + 60, y[mn9] + 55),
                    color=INK, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        clock = ax.text(1.0, 0.0, "", transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=10)

        axr = fig.add_subplot(gs[1, col])
        axr.set_facecolor(BG)
        axr.plot(t_grid, rates[key], color="#3a3a37", lw=2)          # full trace, faint
        (line,) = axr.plot([], [], color=INK, lw=2)
        axr.set_xlim(0, t_end); axr.set_ylim(0, 260)
        axr.set_yticks([0, 100, 200]); axr.set_xticks([0, 250, 500, 750, 1000])
        axr.tick_params(colors=INK2, labelsize=9, length=0)
        for s in axr.spines.values():
            s.set_visible(False)
        axr.grid(axis="y", color="#2e2e2c", lw=0.8)
        axr.set_xlabel("time (ms)", color=INK2, fontsize=9)
        axr.text(0.0, 1.02, f"MN9 firing rate (Hz), mean over the trial {totals[key]} Hz",
                 transform=axr.transAxes, color=INK, fontsize=10, va="bottom")
        arts.append((key, halo, sc, line, clock))

    # legend (text in ink, colored marks carry identity)
    for k, (lab, c) in enumerate([("sugar taste neuron", C_SUGAR), ("bitter taste neuron", C_BITTER),
                                  ("any other neuron", C_OTHER)]):
        yl = 1 - (1.32 if male else 1.04) / H_IN
        fig.text(0.03 + k * 0.16, yl, "●", color=c, fontsize=12, va="baseline")
        fig.text(0.045 + k * 0.16, yl, lab, color=INK2, fontsize=10, va="baseline")

    def draw(t_now: float):
        out = []
        for key, halo, sc, line, clock in arts:
            g = _glow(d[f"{key}_t"], d[f"{key}_i"], n, t_now)
            idx = np.flatnonzero((g > 0.05) & ok)
            a = np.clip(g[idx], 0, 1.5) / 1.5
            rgb = np.array([role_col[min(int(r), 2)] if r != 3 else to_rgb(INK) for r in role[idx]]).reshape(-1, 3)
            xy = np.c_[x[idx], y[idx]]
            hs, cs = ((15, 90), (4, 16)) if male else ((40, 260), (8, 30))   # many more neurons fire in the male
            halo.set_offsets(xy); halo.set_sizes(hs[0] + hs[1] * a); halo.set_facecolors(np.c_[rgb, 0.10 + 0.15 * a])
            sc.set_offsets(xy); sc.set_sizes(cs[0] + cs[1] * a); sc.set_facecolors(np.c_[rgb, 0.55 + 0.45 * a])
            m = t_grid <= t_now
            line.set_data(t_grid[m], rates[key][m])
            clock.set_text(f"t = {t_now:4.0f} ms")
            out += [halo, sc, line, clock]
        return out

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(GIF, writer=PillowWriter(fps=10), dpi=72, savefig_kwargs={"facecolor": BG})
    _shrink_gif(GIF)
    print(f"saved {GIF.relative_to(ROOT)} ({GIF.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")
    draw(500.0)
    fig.savefig(STILL, facecolor=BG)
    print(f"saved {STILL.relative_to(ROOT)}")


if __name__ == "__main__":
    {"simulate": simulate, "render": render, "positions": positions}[sys.argv[1]]()
