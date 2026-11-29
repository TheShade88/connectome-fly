"""Gate: CalculiX truss vs the reference values (models/truss_reference_values.txt).

usage: uv run python scripts/truss_check_calculix.py

Checks, for the five reference designs:
  * every member force (CalculiX, from its stress tensor) within 1 % of the numpy solver
  * group utilisations and mass within 1 % of reference_values.txt
  * the 16 listed member forces of [4,4,4,4] within 1 % of reference_values.txt
  * displacement-recovered forces agree with stress-recovered forces (internal cross-check)
Reports wall time per CalculiX solve.
"""
import re, sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.fea import truss as T
from flyfea.fea import ccx_truss as C

TOL = 0.01
ref_txt = open("models/truss_reference_values.txt").read()
designs = []
for m in re.finditer(r"\[([\d, ]+)\] mass=([\d.]+) util_max=[\d.]+ groups= \[([\d., ]+)\]", ref_txt):
    designs.append(([int(v) for v in m.group(1).split(",")], float(m.group(2)),
                    np.array([float(v) for v in m.group(3).split(",")])))
ref_F = np.array([float(m.group(1)) for m in re.finditer(r"F=\s*(-?[\d.]+) N", ref_txt)])
assert len(designs) == 5 and len(ref_F) == 16, "could not parse reference_values.txt"

def rel(a, b):
    return np.abs(a - b) / np.maximum(np.abs(b), 1e-9)

ok, times = True, []
print(f"CalculiX: {C.CCX_EXE}\n")
print(f"{'design':>14} {'mass ccx':>9} {'mass ref':>9} {'max dF vs numpy':>16} {'max dU_g vs ref':>16} "
      f"{'F(S) vs F(u)':>13} {'t [s]':>6}  verdict")
for idx, m_ref, ug_ref in designs:
    t0 = time.perf_counter(); rc = C.solve_idx(idx); times.append(time.perf_counter() - t0)
    rn = T.solve_idx(idx)
    eF = rel(rc.forces, rn.forces).max()
    eU = rel(T.group_util(rc), ug_ref).max()
    eM = rel(np.array([rc.mass]), np.array([m_ref]))[0]
    eX = rel(rc.forces_u, rc.forces).max()
    good = eF < TOL and eU < TOL and eM < TOL and eX < TOL
    ok &= good
    print(f"{str(idx):>14} {rc.mass:9.3f} {m_ref:9.3f} {eF:16.2e} {eU:16.2e} {eX:13.2e} {times[-1]:6.2f}  "
          f"{'PASS' if good else 'FAIL'}")

rc = C.solve_idx([4, 4, 4, 4], keep=True)
eR = rel(rc.forces, ref_F)
print("\n[4,4,4,4] member forces, CalculiX vs reference_values.txt:")
for m, (i, j, g) in enumerate(T.MEMBERS):
    print(f"{m:2d} n{i}-n{j} grp{g}  ccx {rc.forces[m]:12.3f} N  ref {ref_F[m]:12.3f} N  rel {eR[m]:.2e}")
ok &= bool(eR.max() < TOL)
print(f"\nmax rel force error vs reference: {eR.max():.2e}")
print(f"wall time per ccx solve: mean {np.mean(times):.3f} s, max {np.max(times):.3f} s "
      f"(numpy: ~{3.3 / 8**4 * 1e3:.2f} ms)")
print(f"\nGATE: {'PASS' if ok else 'FAIL'}")
