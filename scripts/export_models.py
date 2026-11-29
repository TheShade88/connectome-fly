"""Write the CalculiX input decks shipped in models/ (and solve them, so .dat/.frd can be opened).

usage: python scripts/export_models.py
  models/truss_optimum_96.9kg/   2D truss, global optimum [2,3,1,2] (T3D2)
  models/truss_reference_4444/   2D truss [4,4,4,4], member forces listed in models/truss_reference_values.txt
  models/jacket_best_339t/       OC4-type jacket + tower + rotor, best-known design [4,2,0,4,3,2,0]:
                                   analysis_u1/job.inp   (U1 Timoshenko beams: the analysis model)
                                   display_b32r/job.inp  (B32R pipe beams, PrePoMax display only: its stresses are NOT valid)
  models/jacket_oc4like_676t/    the same for the OC4-like reference sizing [5,5,7,7,7,7,7]
Needs CalculiX (env FLYFEA_CCX or `ccx` on PATH).
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
from flyfea.fea import ccx_truss as CT, ccx_jacket as CJ, jacket_loads as LD

for name, idx in (("truss_optimum_96.9kg", [2, 3, 1, 2]), ("truss_reference_4444", [4, 4, 4, 4])):
    r = CT.solve_idx(idx, workdir=Path("models") / name, frd=True)
    print(f"{name}: mass {r.mass:.1f} kg, util_max {r.util_max:.3f}")
m = CJ.mesh()
for name, idx in (("jacket_best_339t", [4, 2, 0, 4, 3, 2, 0]), ("jacket_oc4like_676t", [5, 5, 7, 7, 7, 7, 7])):
    d = Path("models") / name
    r = CJ.solve_idx(idx, workdir=d / "analysis_u1")
    loads = LD.design_loads(m, idx)
    (d / "display_b32r").mkdir(parents=True, exist_ok=True)
    (d / "display_b32r" / "job.inp").write_text(CJ.write_twin(m, idx, loads))
    subprocess.run([str(CJ.CCX_EXE), "-i", "job"], cwd=d / "display_b32r", capture_output=True)
    print(f"{name}: {r.mass / 1e3:.1f} t, group util {[round(float(u), 2) for u in r.group_util]}")
