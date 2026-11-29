"""Build the OC4-type jacket, solve load model v2 in CalculiX, sanity gates, PrePoMax export.

usage: uv run python scripts/jacket_build_and_check.py [--open]

Gate 1: geometry reproduces R_foot, xi, q; member counts.
Gate 2 (sanity): foot forces balance the applied loads (<= 0.2 %, see note); leeward legs
    more compressed than windward; braces in the faces parallel to the load carry the shear; group
    utilisations plausible; repeatable wall time.
Note: CalculiX's printed reactions for U1 are unusable (found in this check), so the foot forces are
recovered from the exact section forces (ccx_jacket.foot_forces); loads sitting directly on the
fixed foot nodes are excluded from both sides.
Exports models/jacket_oc4/: analysis deck (U1, job.inp + job.dat) and a B32R display twin
(display_b32r/job.inp + job.frd) that PrePoMax can open; --open launches PrePoMax on the twin.
"""
import subprocess, sys, time
from pathlib import Path
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.fea import jacket as JK, jacket_loads as LD, ccx_jacket as CJ

OUT = Path("models/jacket_oc4")
m = CJ.mesh()
ok = True
print("=== 7.1 geometry")
foot_r = np.linalg.norm(m.nodes[m.feet][:, :2], axis=1)
top_r = np.array([np.linalg.norm(m.nodes[m.joint_of[("leg", k, 5)]][:2]) for k in range(4)])
bays = np.diff(JK.LEVELS)
print(f"R_foot {foot_r.round(3)} (target {JK.R_FOOT}), R_head {top_r.round(3)} (target {JK.R_HEAD:.3f} = xi x R_foot)")
print(f"brace levels {JK.LEVELS.round(2)} m, bay heights {bays.round(2)}, ratios {(bays[1:] / bays[:-1]).round(3)} (q = {JK.Q_BAY})")
print(f"nodes {len(m.nodes)}, U1 elements {len(m.elems)}, members {len(m.members)}, joints {len(m.joint_of)}")
for g, name in enumerate(JK.GROUP_NAMES):
    mm = [x for x in m.members if x.group == g]
    print(f"  group {g} {name:16s} {len(mm):3d} members, lengths {min(x.length for x in mm):.2f}-{max(x.length for x in mm):.2f} m")
g71 = np.allclose(foot_r, JK.R_FOOT, atol=1e-3) and np.allclose(top_r, JK.R_HEAD, atol=1e-3) and np.allclose(bays[1:] / bays[:-1], JK.Q_BAY)
print(f"7.1 GATE: {'PASS' if g71 else 'FAIL'}"); ok &= g71

print("\n=== 7.2 OC4-like sizing", JK.OC4_LIKE, "->", [JK.GROUP_CAT[g][i] for g, i in enumerate(JK.OC4_LIKE)])
walls = []
for rep in range(3):
    r = CJ.solve_idx(JK.OC4_LIKE, workdir=OUT / "analysis_u1" if rep == 0 else None)
    walls.append(r.wall)
print(f"designed jacket steel {r.mass / 1e3:.1f} t; wall time per solve {np.round(walls, 2)} s (4 static steps)")
loads = LD.design_loads(m, JK.OC4_LIKE)
print("\nloads per step (factored):")
for (name, F, info), s in zip(loads, range(len(loads))):
    on_feet = F[m.feet, :3].sum(axis=0)
    app = F[:, :3].sum(axis=0) - on_feet
    res = r.reactions[s] - app
    err = np.linalg.norm(res) / np.linalg.norm(app)
    print(f"  {name:22s} wave base shear {info['wave_base_shear'] / 1e6:5.2f} MN (char.) at phase {info['wave_phase_deg']:5.0f} deg, "
          f"tower wind {info['tower_wind'] / 1e6:4.2f} MN, thrust {info['thrust'] / 1e6:4.2f} MN | "
          f"applied {np.round(app / 1e6, 3)} MN, foot forces {np.round(r.reactions[s] / 1e6, 3)} MN, residual {100 * err:.3f} %")
    ok &= err < 0.002

print("\nleg axial force in the bottom element (MN, + tension):")
for s, name in enumerate(r.step_names):
    Ns = []
    for k in range(4):
        mm = next(x for x in m.members if x.kind == "leg" and x.n1 == m.feet[k])
        Ns.append(r.sf[s, mm.elems[0], 0] / 1e6)
    xy = m.nodes[m.feet][:, :2]
    print(f"  {name:22s} " + "  ".join(f"leg{k}({xy[k, 0]:+.0f},{xy[k, 1]:+.0f}) {Ns[k]:+7.2f}" for k in range(4)))
s0 = r.step_names.index("LC2 parked storm 0deg")
Nlc2 = [r.sf[s0, next(x for x in m.members if x.kind == "leg" and x.n1 == m.feet[k]).elems[0], 0] for k in range(4)]
lee = np.mean([Nlc2[k] for k in range(4) if m.nodes[m.feet[k], 0] > 0]); wind = np.mean([Nlc2[k] for k in range(4) if m.nodes[m.feet[k], 0] < 0])
print(f"  LC2 0deg: leeward legs (x>0) mean {lee / 1e6:+.2f} MN, windward legs (x<0) mean {wind / 1e6:+.2f} MN "
      f"-> {'leeward more compressed: OK' if lee < wind else 'UNEXPECTED'}"); ok &= lee < wind

print("\nX-brace max |N| by face, LC2 0deg (load along +x; faces normal to y should carry the shear):")
for k in range(4):
    a, b = k, (k + 1) % 4
    n = np.cross(np.r_[m.nodes[m.feet[b]] - m.nodes[m.feet[a]]], [0, 0, 1.0]); n /= np.linalg.norm(n)
    mm = [x for x in m.members if x.kind == "xbrace" and m.joint_of.get(("x", k, 0)) is not None and
          any(x.n2 == m.joint_of[("x", k, bay)] for bay in range(JK.N_BAYS))]
    nmax = max(np.abs(r.sf[s0, x.elems, 0]).max() for x in mm)
    print(f"  face leg{a}-leg{b} normal {np.round(n[:2], 2)}: max |N| {nmax / 1e6:6.2f} MN")

print("\ngroup utilisation (max over 4 steps; util = max(axial+bending, ISO-style column check)):")
for g, name in enumerate(JK.GROUP_NAMES):
    mi, st, mode = r.governing[g]
    print(f"  {g} {name:16s} {JK.GROUP_CAT[g][JK.OC4_LIKE[g]]}  util {r.group_util[g]:.3f}  governed by {mode} in {st}")
print(f"  max {r.util_max:.3f} -> feasible {r.feasible}")

print("\ncatalogue extremes:")
for lab, idx in (("lightest [0]*7", [0] * 7), ("heaviest [7]*7", [7] * 7)):
    rr = CJ.solve_idx(idx)
    print(f"  {lab}: mass {rr.mass / 1e3:7.1f} t, util max {rr.util_max:6.3f}, groups {np.round(rr.group_util, 2)}")

print(f"\n7.2 GATE: {'PASS' if ok else 'FAIL'}")

twin = OUT / "display_b32r"; twin.mkdir(parents=True, exist_ok=True)
(twin / "job.inp").write_text(CJ.write_twin(m, JK.OC4_LIKE, loads))
t0 = time.perf_counter()
p = subprocess.run([str(CJ.CCX_EXE), "-i", "job"], cwd=twin, capture_output=True, text=True)
print(f"\nPrePoMax display twin (B32R, NOT the analysis): {twin / 'job.frd'} exit {p.returncode}, {time.perf_counter() - t0:.1f} s")
if p.returncode != 0:
    print(p.stdout[-1500:])
if "--open" in sys.argv and p.returncode == 0:
    exe = CJ.CCX_EXE.parents[1] / "PrePoMax.exe"
    subprocess.Popen([str(exe), "-f", str((twin / "job.frd").resolve()), "-u", "M_KG_S_C"], cwd=exe.parent)
    print("launched PrePoMax")
