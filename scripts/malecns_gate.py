"""MaleCNS gate: does the male fly reproduce the Shiu et al. feeding behaviour? (docs/malecns.md)

Same tests as the FlyWire reproduction (150.0 / 14.4 Hz) and the intact curve of the shuffled-connectome control (FlyWire seeds
8000-8002: sugar 0/40/80/150 -> MN9 0/67/125/151 Hz). Network: MaleCNS v1.0 with FlyWire-equivalent
synapse counts (raw / 1.98), Shiu rules unchanged, readout MN9_L. Criteria fixed before the run:
  G1 silence   no input -> readout MN9 0 Hz
  G2 sugar     sugar 150 Hz, 5 trials, seed 0 -> readout MN9 >= 50 Hz
  G3 bitter    sugar 150 + bitter 150 Hz, 5 trials, seed 0 -> <= 25 % of G2
  G4 graded    sugar 0/40/80/150 Hz, 1 trial, seeds 8000-8002 -> mean non-decreasing
Diagnostic (not gated): the same G2/G3 pokes on raw MaleCNS counts (no 1.98 conversion).

  python scripts/malecns_gate.py      (about 6 min; needs scripts/get_malecns_data.py first)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)

from flypoke import sim as S                     # noqa: E402
from flyfea.brain import malecns                       # noqa: E402
from flyfea.brain.fly import FlyJudge                  # noqa: E402

LOG = ROOT / "logs" / "fly_calls_malecns.jsonl"


def main() -> None:
    t0 = time.perf_counter()
    j = FlyJudge(log_path=LOG, connectome="malecns")
    net = j.net
    print(f"MaleCNS network: {net.n:,} neurons, {net.W.nnz:,} connections (>= 5 FlyWire-equivalent synapses), "
          f"{abs(net.W).sum():,.0f} equivalent synapses; load {time.perf_counter() - t0:.1f} s")
    print(f"populations: sugar {len(j.sugar)} (FlyWire 129), bitter {len(j.bitter)} (65), low-salt {len(j.lowsalt)} (19); "
          f"readout MN9_L body {net.neurons.root_id[j.mn9[1]]}, MN9_R body {net.neurons.root_id[j.mn9[0]]}")

    def poke(drive, trials, seed, tag):
        r = j.poke_channels(drive, trials=trials, seed=seed, tag=tag)
        print(f"  {tag:10s} {str(drive):38s} seed {seed:5d} x{trials}: MN9_L {r.mn9_l:6.1f} Hz  MN9_R {r.mn9_r:6.1f} Hz  "
              f"({r.wall_s:.1f} s)")
        return r

    print("\nG1-G3 (Phase 1 protocol)")
    g1 = poke({}, 1, 0, "silence")
    g2 = poke({"sugar": 150}, 5, 0, "sugar")
    g3 = poke({"sugar": 150, "bitter": 150}, 5, 0, "bitter")

    print("\nG4 sugar curve (Phase 8 intact protocol)")
    curve = {s: [] for s in (0, 40, 80, 150)}
    for seed in (8000, 8001, 8002):
        for s in curve:
            curve[s].append(poke({"sugar": s} if s else {}, 1, seed, "curve").rate)
    means = [float(np.mean(curve[s])) for s in curve]

    # activity spread at sugar 150 (one trial, seed 0), compared later with FlyWire 558 neurons / 200 ms
    rec = S.run(net, [S.Stimulus(j.sugar, 150)], S.Params(t_run=1000.0), n_trials=1, seed=0)
    active = int((rec.rates(net.n) > 0).sum())
    sc = net.neurons["super_class"].astype("string").fillna("?")
    top = sc.iloc[np.unique(rec.ids)].value_counts().head(6).to_dict()
    print(f"\nspread at sugar 150 Hz, 1 s: {len(rec.ids):,} spikes, {active:,} neurons fired; by superclass {top}")

    print("\nDiagnostic: raw MaleCNS counts (no FlyWire-equivalent conversion)")
    raw = malecns.build_network(min_syn_eq=5, syn_scale=1.0)
    for drive, tag in [({"sugar": 150}, "raw_sugar"), ({"sugar": 150, "bitter": 150}, "raw_bitter")]:
        stim = [S.Stimulus(j.channels[k], hz) for k, hz in drive.items()]
        t = time.perf_counter()
        rr = S.run(raw, stim, S.Params(t_run=1000.0), n_trials=5, seed=0)
        r = rr.rates(raw.n)
        wall = time.perf_counter() - t
        print(f"  {tag:10s} {str(drive):38s} seed     0 x5: MN9_L {r[j.mn9[1]]:6.1f} Hz  MN9_R {r[j.mn9[0]]:6.1f} Hz  "
              f"neurons fired {(r > 0).sum():,} ({wall:.1f} s)")
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), "tag": tag, "connectome": "malecns_rawcounts", "drive": drive,
                                 "sugar_hz": drive.get("sugar", 0.0), "bitter_hz": drive.get("bitter", 0.0),
                                 "trials": 5, "t_run_ms": 1000.0, "seed": 0, "mn9_r": float(r[j.mn9[0]]),
                                 "mn9_l": float(r[j.mn9[1]]), "wall_s": round(wall, 2)}) + "\n")

    gates = {
        "G1 silence (0 Hz)": g1.rate == 0,
        "G2 sugar >= 50 Hz": g2.rate >= 50,
        "G3 bitter <= 25 % of G2": g3.rate <= 0.25 * g2.rate,
        "G4 graded (non-decreasing means)": all(b >= a for a, b in zip(means, means[1:])),
    }
    print("\nSummary (readout MN9_L)          MaleCNS        FlyWire reference")
    print(f"  sugar 150 Hz, 5 trials           {g2.rate:6.1f} Hz      150.0 Hz")
    print(f"  sugar 150 + bitter 150           {g3.rate:6.1f} Hz       14.4 Hz")
    print(f"  curve 0/40/80/150 (mean of 3)    {' / '.join(f'{m:.0f}' for m in means)} Hz   0 / 67 / 125 / 151 Hz")
    for k, v in gates.items():
        print(f"  {k:34s} {'PASS' if v else 'FAIL'}")
    print(f"GATE: {'PASS' if all(gates.values()) else 'FAIL'}   total {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
