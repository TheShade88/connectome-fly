"""Does U1 behave as a true beam? Textbook cases vs hand calculations.

usage: uv run python scripts/u1_textbook_beams.py

Pipe D 0.76 m x t 19 mm (a jacket brace), L 10 m along x, E 210 GPa, kappa 0.5, 20 U1 elements,
orientation vector projected exactly perpendicular. Distributed load q applied as lumped
nodal loads (U1 has no body forces), so section forces are compared with the statics of exactly
those nodal loads, and deflections with the continuous formula (+ Timoshenko shear term).
  A  simply supported, UDL      : mid deflection 5qL^4/384EI + qL^2/8kGA, mid M qL^2/8
  B  fixed-fixed, UDL           : end M qL^2/12 (statically indeterminate: tests stiffness), mid defl qL^4/384EI + qL^2/8kGA
  C  inclined 3D cantilever, biaxial tip load + torque : deflection, |M| at root, T
  D  *BUCKLE (linear buckling)   on a cantilever column: Pcr = pi^2 EI / (4 L^2)          [capability test]
  E  *FREQUENCY (modal)          on the cantilever: f1 = 1.875^2/(2 pi) sqrt(EI/(m L^4))   [capability test]
Gate for A-C: 1 %.
"""
import subprocess, sys
from pathlib import Path
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
from flyfea.fea import jacket as JK, ccx_jacket as CJ

RUN = Path("runs/beam/simple"); RUN.mkdir(parents=True, exist_ok=True)
E, NU, G, K = JK.E, JK.NU, JK.G_MOD, JK.KAPPA
D, T = 0.76, 0.019
A, I, J = JK.tube_props(D, T)
L, N, q = 10.0, 20, 10e3
RHO = 7850.0


def deck(axis, bcs, loads, extra_step=None, step_out=("U",), density=False, n=None):
    global N
    N = n or N
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    s = ["*NODE"] + [f"{i + 1}, {x:.9f}, {y:.9f}, {z:.9f}" for i, (x, y, z) in enumerate(ax * L * k / N for k in range(N + 1))]
    s += ["*USER ELEMENT, TYPE=U1, INTEGRATION POINTS=2, MAXDOF=6, NODES=2", "*ELEMENT, TYPE=U1, ELSET=EB"]
    s += [f"{e + 1}, {e + 1}, {e + 2}" for e in range(N)]
    s += ["*NSET, NSET=NALLX"] + CJ._lines(range(1, N + 2))
    s += ["*MATERIAL, NAME=S", "*ELASTIC", f"{E}, {NU}"] + (["*DENSITY", f"{RHO}"] if density else [])
    s += ["*BEAM SECTION, ELSET=EB, MATERIAL=S, SECTION=GENERAL", f"{A:.8e}, {I:.8e}, 0., {I:.8e}, {K}, {J:.8e}", CJ._orient(ax)]
    s += ["*BOUNDARY"] + [f"{n}, {a}, {b}" for n, a, b in bcs]
    if extra_step:
        s += extra_step
    else:
        s += ["*STEP", "*STATIC", "*CLOAD"] + [f"{n}, {d}, {v:.8e}" for n, d, v in loads]
        s += ["*NODE PRINT, NSET=NALLX", "U", "*EL PRINT, ELSET=EB", "S", "*END STEP"]
    return "\n".join(s) + "\n"


def run(name, text):
    (RUN / f"{name}.inp").write_text(text)
    p = subprocess.run([str(CJ.CCX_EXE), "-i", name], cwd=RUN, capture_output=True, text=True)
    return p, (RUN / f"{name}.dat").read_text() if (RUN / f"{name}.dat").exists() else ""


def disp(txt, node):
    for line in txt.split("displacements")[1].splitlines():
        f = line.split()
        if f and f[0] == str(node):
            return np.array([float(v) for v in f[1:4]])


def report(label, got, want, ok):
    e = abs(got - want) / abs(want)
    print(f"  {label:42s} U1 {got: .5e}   hand {want: .5e}   error {100 * e:6.3f} %")
    return ok and e < 0.01


ok = True
le = L / N
w = np.full(N + 1, q * le); w[[0, -1]] /= 2                  # lumped UDL
xn = np.linspace(0, L, N + 1); xm = (np.arange(N) + 0.5) * le
mid = N // 2 + 1
print(f"Pipe D {D} m x t {T * 1e3:.0f} mm: A {A:.5f} m2, I {I:.5e} m4; L {L} m, {N} U1 elements, q {q / 1e3:.0f} kN/m\n")

print("A  simply supported beam, UDL (lumped)")
loads = [(k + 1, 3, -w[k]) for k in range(N + 1)]
p, txt = run("A_ss", deck([1, 0, 0], [(1, 1, 4), (N + 1, 2, 3)], loads))
sf = CJ._parse(txt, 1, N)[0]
R = q * L / 2 - w[0]                                         # reaction through the beam (end-node load goes straight to support)
M_stat = R * xm - np.array([np.sum(w[1:-1][(xn[1:-1] < x)] * (x - xn[1:-1][xn[1:-1] < x])) for x in xm])
ok = report("max |M| at element midpoints vs statics", np.abs(np.hypot(sf[:, 1], sf[:, 2])).max(), M_stat.max(), ok)
ok = report("midspan deflection vs 5qL^4/384EI + shear", -disp(txt, mid)[2], 5 * q * L**4 / (384 * E * I) + q * L**2 / (8 * K * G * A), ok)

print("B  fixed-fixed beam, UDL (statically indeterminate)")
p, txt = run("B_ff", deck([1, 0, 0], [(1, 1, 6), (N + 1, 1, 6)], loads))
sf = CJ._parse(txt, 1, N)[0]
M_end_mid = q * L**2 / 12 - q * L / 2 * xm[0] + q * xm[0]**2 / 2       # continuous M at the first element midpoint
ok = report("|M| at first element midpoint vs qL^2/12 theory", np.hypot(sf[0, 1], sf[0, 2]), M_end_mid, ok)
ok = report("midspan deflection vs qL^4/384EI + shear", -disp(txt, mid)[2], q * L**4 / (384 * E * I) + q * L**2 / (8 * K * G * A), ok)

print("C  inclined 3D cantilever, biaxial tip load + torque")
ax = np.array([0.3, 0.2, 0.93]); ax /= np.linalg.norm(ax)
e1 = np.cross(ax, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
P1, P2, Tq = 60e3, 80e3, 50e3
F = P1 * e1 + P2 * e2; Mt = Tq * ax
loads = [(N + 1, d + 1, F[d]) for d in range(3)] + [(N + 1, d + 4, Mt[d]) for d in range(3)]
p, txt = run("C_3d", deck(ax, [(1, 1, 6)], loads))
sf = CJ._parse(txt, 1, N)[0]
P = np.hypot(P1, P2)
ok = report("tip deflection magnitude vs PL^3/3EI + PL/kGA", np.linalg.norm(disp(txt, N + 1)), P * L**3 / (3 * E * I) + P * L / (K * G * A), ok)
ok = report("|M| at root element midpoint vs P (L - le/2)", np.hypot(sf[0, 1], sf[0, 2]), P * (L - le / 2), ok)
ok = report("torque vs applied", abs(sf[0, 3]), Tq, ok)
ok = report("axial force ~ 0 (checked as |N| + 1 kN vs 1 kN)", abs(sf[0, 0]) + 1e3, 1e3, ok)

print("D  *BUCKLE capability (cantilever column, axial unit load)")
st = ["*STEP", "*BUCKLE", "3", "*CLOAD", f"{N + 1}, 1, -1.", "*END STEP"]
p, txt = run("D_buckle", deck([1, 0, 0], [(1, 1, 6)], [], extra_step=st))
pcr = np.pi**2 * E * I / (4 * L**2)
if p.returncode == 0 and "buckling factor" in txt.lower():
    bf = [float(l.split()[1]) for l in txt.split("B U C K L I N G   F A C T O R   O U T P U T")[1].splitlines() if l.split()[:1] and l.split()[0].isdigit()][0]
    report("buckling load vs pi^2 EI / 4L^2", bf, pcr, True)
else:
    print(f"  *BUCKLE with U1: NOT SUPPORTED (exit {p.returncode}): {[l.strip() for l in p.stdout.splitlines() if 'ERROR' in l][:2]}")

print("E  *FREQUENCY capability (cantilever, steel density)")
st = ["*STEP", "*FREQUENCY", "3", "*END STEP"]
p, txt = run("E_freq", deck([1, 0, 0], [(1, 1, 6)], [], extra_step=st, density=True))
m_line = RHO * A
f1 = 1.875**2 / (2 * np.pi) * np.sqrt(E * I / (m_line * L**4))
if p.returncode == 0 and "E I G E N V A L U E   O U T P U T" in txt:
    rows = [l.split() for l in txt.split("E I G E N V A L U E   O U T P U T")[1].splitlines() if l.split()[:1] and l.split()[0].isdigit()]
    report("first frequency vs Euler-Bernoulli cantilever", float(rows[0][3]), f1, True)
else:
    print(f"  *FREQUENCY with U1: NOT SUPPORTED (exit {p.returncode}): {[l.strip() for l in p.stdout.splitlines() if 'ERROR' in l][:2]}")
print(f"\nGATE (A-C within 1 %): {'PASS' if ok else 'FAIL'}")

print("\nB2 fixed-fixed midspan deflection, mesh convergence (U1 is a 2-node Timoshenko element)")
for n in (10, 20, 40, 80):
    N = n; le = L / N
    w = np.full(N + 1, q * le); w[[0, -1]] /= 2
    p, txt = run(f"B_ff_n{n}", deck([1, 0, 0], [(1, 1, 6), (N + 1, 1, 6)], [(k + 1, 3, -w[k]) for k in range(N + 1)], n=n))
    hand = q * L**4 / (384 * E * I) + q * L**2 / (8 * K * G * A)
    print(f"  {n:3d} elements (le/D {le / D:.2f}): {-disp(txt, N // 2 + 1)[2]:.5e} vs {hand:.5e}  error {100 * (-disp(txt, N // 2 + 1)[2] / hand - 1):+.2f} %")
