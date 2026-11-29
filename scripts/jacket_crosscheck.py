"""Cross-check: CalculiX U1 vs independent numpy 3D frame vs standard B32R/PIPE beams.

usage: uv run python scripts/jacket_crosscheck.py

For a few designs, same mesh / sections / loads / supports:
  U1     -- the analysis model (ccx_jacket)
  numpy  -- textbook Timoshenko frame, no CalculiX (frame3d)
  B32R   -- standard PrePoMax pipe beams, per = 2 / 8 U1 elements per B32R, and 1 per member
Reports group utilisations, element section-force agreement U1 vs numpy, equilibrium, wall time.
Gate for U1: group util within 1 % of numpy for every design. B32R: reported, not gated.
"""
import sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.fea import jacket as JK, jacket_loads as LD, ccx_jacket as CJ, frame3d as F3, ccx_jacket_b32r as CB

DESIGNS = {"OC4-like": JK.OC4_LIKE, "all 3": [3] * 7, "all 6": [6] * 7, "mixed": [2, 3, 3, 4, 4, 3, 2]}
B32R_VARIANTS = {"B32R per2": 2, "B32R per8": 8, "B32R 1/member": None}
m = CJ.mesh()
ok = True
rows = {}
for dname, idx in DESIGNS.items():
    print(f"=== {dname} {idx}")
    r = CJ.solve_idx(idx)
    loads = LD.design_loads(m, idx)
    t0 = time.perf_counter(); sf_np, reac_np = F3.solve(m, idx, loads); t_np = time.perf_counter() - t0
    _, gu_np, _ = CJ.utilisation(m, idx, sf_np, r.step_names)
    jk = np.array([m.members[mi].group >= 0 for mi in m.elem_member])
    dN = np.abs(r.sf[:, jk, 0] - sf_np[:, jk, 0]).max() / np.abs(sf_np[:, jk, 0]).max()
    Mu = np.hypot(r.sf[:, jk, 1], r.sf[:, jk, 2]); Mn = np.hypot(sf_np[:, jk, 1], sf_np[:, jk, 2])
    dM = np.abs(Mu - Mn).max() / Mn.max()
    app = np.array([F[:, :3].sum(axis=0) for _, F, _ in loads])
    eq_np = np.abs(reac_np - app).max() / np.abs(app).max()
    print(f"  U1 vs numpy element section forces: max |dN| {100 * dN:.3f} % of max N, max |d|M|| {100 * dM:.3f} % of max M; "
          f"numpy equilibrium residual {100 * eq_np:.1e} %")
    res = {"U1 (ccx)": (r.group_util, r.wall), "numpy frame": (gu_np, t_np)}
    for vname, per in B32R_VARIANTS.items():
        gu, _, _, wall, nb = CB.solve_idx(idx, per=per)
        res[f"{vname} ({nb} el)"] = (gu, wall)
    for k, (gu, wall) in res.items():
        d = 100 * np.max(np.abs(gu - gu_np) / gu_np)
        print(f"  {k:24s} groups {np.round(gu, 3)}  max diff vs numpy {d:6.2f} %  {wall:5.1f} s")
        rows.setdefault(k.split(" (")[0], []).append(d)
    ok &= 100 * np.max(np.abs(r.group_util - gu_np) / gu_np) < 1.0
print("\nworst group-util difference vs numpy over all designs:")
for k, v in rows.items():
    print(f"  {k:16s} {max(v):6.2f} %")
print(f"\nU1 GATE (within 1 % of the independent numpy frame): {'PASS' if ok else 'FAIL'}")
