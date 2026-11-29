"""Interactive 3D brain page: packs the brain_visual.py spike recordings into one HTML page.

usage: python scripts/brain3d_page.py   (after `brain_visual.py simulate` and `simulate malecns`)

Inputs : results/brain_spikes.npz (FlyWire, seed 9100, sugar 80 / + bitter 200)
         results/brain_spikes_malecns.npz (MaleCNS, seed 9100, sugar 120 / + bitter 200)
         scripts/brain3d_template.html
Output : docs/brain3d.html (self-contained; three.js r128 from cdnjs + OrbitControls from jsDelivr)

Per brain: every neuron that fires in either poke (with its role) + a fixed random sample of 30,000 other
neurons as the outline (seed 0). Positions in um as int16, centred on the brain's centroid. Spikes:
time in 0.1 ms (uint16) and the index into the active set (uint16), sorted by time.
"""
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_BG = 30_000


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def pack(npz: Path, label: str, sub: str, drives: dict, view: str) -> dict:
    d = np.load(npz)
    pos, role = d["pos"].astype(float), d["role"]
    ro = int(d["readout"]) if "readout" in d else int(d["mn9"][0])
    ok = np.isfinite(pos).all(axis=1)
    keys = ["compliant", "overstressed"]
    active = np.unique(np.concatenate([d[f"{k}_i"] for k in keys] + [[ro]]))
    active = active[ok[active]]
    rng = np.random.default_rng(0)
    rest = np.setdiff1d(np.flatnonzero(ok), active)
    bg = np.sort(rng.choice(rest, size=min(N_BG, len(rest)), replace=False))
    order = np.r_[active, bg]
    centre = pos[ok].mean(axis=0)
    p = np.round(pos[order] - centre).astype(np.int16)
    local = -np.ones(len(pos), dtype=np.int64)
    local[active] = np.arange(len(active))
    out = {"label": label, "sub": sub, "view": view, "nTotal": int(len(pos)), "nActive": int(len(active)),
           "nBg": int(len(bg)), "pos": b64(p), "role": b64(role[active].astype(np.uint8)),
           "readout": int(local[ro]), "scen": {}}
    for k in keys:
        t, i = d[f"{k}_t"], d[f"{k}_i"]
        keep = local[i] >= 0
        t, i = t[keep], local[i[keep]]
        srt = np.argsort(t, kind="stable")
        out["scen"][k] = {"drive": drives[k], "nSpikes": int(len(t)), "nFired": int(len(np.unique(i))),
                          "mn9": int((i == local[ro]).sum()),
                          "t": b64(np.round(t[srt] * 10).astype(np.uint16)), "i": b64(i[srt].astype(np.uint16))}
    assert len(active) < 65536
    return out


if __name__ == "__main__":
    data = {
        "flywire": pack(ROOT / "results" / "brain_spikes.npz", "Female fly", "FlyWire v783, brain only, 139,248 neurons",
                        {"compliant": "sugar 80 Hz", "overstressed": "sugar 80 Hz + bitter 200 Hz"}, "front"),
        "malecns": pack(ROOT / "results" / "brain_spikes_malecns.npz", "Male fly", "MaleCNS v1.0, brain + nerve cord, 164,587 neurons",
                        {"compliant": "sugar 120 Hz", "overstressed": "sugar 120 Hz + bitter 200 Hz"}, "top"),
    }
    tpl = (ROOT / "scripts" / "brain3d_template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = ROOT / "docs" / "brain3d.html"
    out.write_text(html, encoding="utf-8")
    for k, v in data.items():
        print(f"{k}: {v['nActive']:,} active + {v['nBg']:,} outline neurons; spikes "
              + ", ".join(f"{s} {v['scen'][s]['nSpikes']:,}" for s in v["scen"]))
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f} MB)")
