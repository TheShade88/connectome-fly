"""Validate the CalculiX U1 beam element on a pipe cantilever against hand calcs.

usage: uv run python scripts/u1_cantilever_check.py

Findings that led here (summary in docs/technical-report.md):
  * B32R + PIPE (first attempt, log `logs/phase7_0_beam_check_b32r_failed.txt`) is expanded into a solid; its stiffness
    depends on element length / diameter (EA -1.6 % at 2 elements, -29 % at 16 on a 10 m x 1 m
    pipe), so it cannot be calibrated for a jacket with many member lengths. Rejected.
  * U1 is CalculiX's true 2-node Timoshenko beam (6 DOF/node, no expansion):
        *USER ELEMENT, TYPE=U1, INTEGRATION POINTS=2, MAXDOF=6, NODES=2
        *BEAM SECTION, SECTION=GENERAL:  A, I11, I12, I22, kappa, IT  /  local-1 direction
    (5th value = shear correction factor, 6th = torsion constant; found by test).
  * U1 `*EL PRINT S` gives 6 values at 2 points per element. Its shear output is unreliable
    (depends on kappa and mesh), but the AVERAGE of the two points is the exact element-midpoint
    section force: col 0 = N, col 1 / col 2 = bending moments, col 5 = T / 2.
  * U1 has no body forces (*DLOAD GRAV fails), so self-weight is applied as lumped nodal loads.

Cantilever along x, L = 10 m, pipe D 1.0 m x t 30 mm, clamped at x = 0, N_EL elements, kappa 0.5.
Cases: Py, Pz tip force 100 kN | Fx tip axial 1 MN | Tx tip torque 100 kN m | Mz tip moment
1 MN m | Gl self-weight (rho 8500) lumped to nodes.  Hand calcs include Timoshenko shear.
Gate: tip displacement and every element-midpoint section force within 1 %.
"""
import subprocess
from pathlib import Path
import numpy as np

from pathlib import Path as _P; import os as _os, shutil as _sh
ROOT = _P(__file__).resolve().parents[1]; _os.chdir(ROOT)
CCX = Path(_os.environ.get("FLYFEA_CCX", _sh.which("ccx") or "ccx"))
RUN = Path("runs/beam"); RUN.mkdir(parents=True, exist_ok=True)
E, NU, RHO, G_ACC, KAPPA = 210e9, 0.3, 8500.0, 9.81, 0.5
G = E / (2 * (1 + NU))
L, R, T = 10.0, 0.5, 0.03
A = np.pi * (R**2 - (R - T)**2)
I = np.pi / 4 * (R**4 - (R - T)**4)
J = 2 * I
q = RHO * G_ACC * A
DEFL_P = 1e5 * L**3 / (3 * E * I) + 1e5 * L / (KAPPA * G * A)


def lumped_weight(n_el):
    le = L / n_el
    w = np.full(n_el + 1, q * le); w[[0, -1]] /= 2
    return w


def cases(n_el):
    """name: (nodal loads [(node, dof, value)], tip dof index, hand tip value, hand fn(x_mid) -> |section force|)."""
    tip = n_el + 1
    w = lumped_weight(n_el); xn = np.linspace(0, L, n_el + 1)
    m_lumped = lambda x: np.array([np.sum(w[xn > xi] * (xn[xn > xi] - xi)) for xi in np.atleast_1d(x)])
    return {
        "Py": ([(tip, 2, -1e5)], 1, -DEFL_P, lambda x: 1e5 * (L - x)),
        "Pz": ([(tip, 3, -1e5)], 2, -DEFL_P, lambda x: 1e5 * (L - x)),
        "Fx": ([(tip, 1, 1e6)], 0, 1e6 * L / (E * A), lambda x: 1e6 + 0 * x),
        "Tx": ([(tip, 4, 1e5)], 3, 1e5 * L / (G * J), lambda x: 1e5 + 0 * x),
        "Mz": ([(tip, 6, 1e6)], 1, 1e6 * L**2 / (2 * E * I), lambda x: 1e6 + 0 * x),
        "Gl": ([(k + 1, 2, -w[k]) for k in range(1, n_el + 1)], 1,
               -(q * L**4 / (8 * E * I) + q * L**2 / (2 * KAPPA * G * A)), m_lumped),
    }


def deck(n_el, loads):
    s = ["*NODE"] + [f"{k + 1}, {L * k / n_el:.6f}, 0, 0" for k in range(n_el + 1)]
    s += ["*USER ELEMENT, TYPE=U1, INTEGRATION POINTS=2, MAXDOF=6, NODES=2",
          "*ELEMENT, TYPE=U1, ELSET=EB"] + [f"{e + 1}, {e + 1}, {e + 2}" for e in range(n_el)]
    s += ["*NSET, NSET=NTIP", str(n_el + 1)]
    s += ["*MATERIAL, NAME=STEEL", "*ELASTIC", f"{E}, {NU}"]
    s += ["*BEAM SECTION, ELSET=EB, MATERIAL=STEEL, SECTION=GENERAL",
          f"{A:.8e}, {I:.8e}, 0., {I:.8e}, {KAPPA}, {J:.8e}", "0., 0., 1."]
    s += ["*BOUNDARY", "1, 1, 6", "*STEP", "*STATIC", "*CLOAD"] + [f"{n}, {d}, {v:.8e}" for n, d, v in loads]
    s += ["*NODE PRINT, NSET=NTIP", "U", "*EL PRINT, ELSET=EB", "S", "*END STEP", ""]
    return "\n".join(s)


def parse(path, n_el):
    """Tip U (6 dof) and element-midpoint section forces [N, M1, M2, T] per element."""
    U, rows, mode = None, [], None
    for line in open(path):
        t = line.strip()
        if t.startswith("displacements"): mode = "U"; continue
        if t.startswith("stresses"): mode = "S"; continue
        f = t.split()
        if not f or not f[0].lstrip("-")[:1].isdigit():
            continue
        if mode == "U": U = np.array([float(v) for v in f[1:]])
        elif mode == "S": rows.append([float(v) for v in f[2:8]])
    S = np.array(rows).reshape(n_el, 2, 6).mean(axis=1)           # average of the two points
    return U, np.c_[S[:, 0], S[:, 1], S[:, 2], 2 * S[:, 5]]       # N, M1, M2, T (T printed as T/2)


def solve(name, n_el):
    loads, di, d_hand, fn = cases(n_el)[name]
    job = f"u1_{name}_n{n_el}"
    (RUN / f"{job}.inp").write_text(deck(n_el, loads))
    p = subprocess.run([str(CCX), "-i", job], cwd=RUN, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stdout[-1500:])
    U, SF = parse(RUN / f"{job}.dat", n_el)
    return U, SF, di, d_hand, fn


print(f"U1 cantilever: pipe D {2 * R} m t {T * 1e3:.0f} mm, A {A:.5f} m2, I {I:.5e} m4, J {J:.5e} m4, "
      f"kappa {KAPPA}, L {L} m\n")
print("Mesh convergence, tip deflection under 100 kN (hand, Timoshenko: %.5e m):" % -DEFL_P)
for n_el in (4, 8, 16, 32):
    U, *_ = solve("Py", n_el)
    print(f"  {n_el:3d} elements (le/D = {L / n_el / (2 * R):.2f}): {U[1]: .5e}  error {100 * (U[1] / -DEFL_P - 1):+.2f} %")

N_EL = 16
print(f"\nCases at {N_EL} elements (le/D = {L / N_EL / (2 * R):.3f}); section forces at element midpoints:")
ok, cols = True, {}
for name in cases(N_EL):
    U, SF, di, d_hand, fn = solve(name, N_EL)
    x_mid = (np.arange(N_EL) + 0.5) * L / N_EL
    col = int(np.argmax(np.abs(SF).max(axis=0))); cols[name] = ["N", "M1", "M2", "T"][col]
    h = fn(x_mid)
    e_sf = np.max(np.abs(np.abs(SF[:, col]) - h) / np.maximum(h, 1e-9))
    e_d = abs(U[di] - d_hand) / abs(d_hand)
    good = e_d < 0.01 and e_sf < 0.01
    ok &= good
    print(f"  {name:3s} tip U[{di}] {U[di]: .5e} vs {d_hand: .5e} ({100 * e_d:5.2f} %) | {cols[name]:2s} "
          f"max error {100 * e_sf:.4f} % (root-element {abs(SF[0, col]):.5e} vs {h[0]:.5e})  {'PASS' if good else 'FAIL'}")
print(f"\naction -> section-force component: {cols}")
print(f"GATE: {'PASS' if ok else 'FAIL'}")
