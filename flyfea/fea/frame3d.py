"""Independent 3D frame solver (numpy/scipy, direct stiffness): cross-check for the CalculiX U1 jacket.

Textbook 2-node Timoshenko beam, 12 DOF (u, v, w, rx, ry, rz per node), shear factor
Phi = 12 E I / (kappa G A L^2). Same mesh, sections, loads and supports as `ccx_jacket`; no
CalculiX involved. Element end forces f = k_local T u_e; with nodal loads only, N and M vary
linearly inside an element, so the element-midpoint section forces are the average of the
two end values. Reactions come out exactly as K u - F at the fixed DOF.

Returns the same section-force array layout as `ccx_jacket` (steps, elements, 4): N, M_local_z,
M_local_y, T, so `ccx_jacket.utilisation` can be reused unchanged (it only uses N and |M|).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import jacket as JK


def _k_local(L, A, I, J, E=JK.E, G=JK.G_MOD, kappa=JK.KAPPA) -> np.ndarray:
    k = np.zeros((12, 12))
    ea, gj = E * A / L, G * J / L
    k[0, 0] = k[6, 6] = ea; k[0, 6] = k[6, 0] = -ea
    k[3, 3] = k[9, 9] = gj; k[3, 9] = k[9, 3] = -gj
    phi = 12 * E * I / (kappa * G * A * L**2)
    c = E * I / ((1 + phi) * L**3)
    # bending in local x-y plane (v, rz): DOF 1, 5, 7, 11
    for (a, b, cc, d), s in (((1, 5, 7, 11), 1.0), ((2, 4, 8, 10), -1.0)):   # x-z plane: (w, ry), sign flip
        m = c * np.array([[12, 6 * L * s, -12, 6 * L * s],
                          [6 * L * s, (4 + phi) * L**2, -6 * L * s, (2 - phi) * L**2],
                          [-12, -6 * L * s, 12, -6 * L * s],
                          [6 * L * s, (2 - phi) * L**2, -6 * L * s, (4 + phi) * L**2]])
        ids = [a, b, cc, d]
        k[np.ix_(ids, ids)] = m
    return k


def _rotation(p1, p2) -> np.ndarray:
    ex = (p2 - p1) / np.linalg.norm(p2 - p1)
    ref = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ey = np.cross(ref, ex); ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    R = np.vstack([ex, ey, ez])
    T = np.zeros((12, 12))
    for i in range(4):
        T[3 * i:3 * i + 3, 3 * i:3 * i + 3] = R
    return T


def solve(mesh: JK.Mesh, idx, loads) -> tuple[np.ndarray, np.ndarray]:
    """loads: [(name, F (n, 6), info)] -> (sf (steps, elems, 4), reactions (steps, 3))."""
    secs = JK.member_sections(mesh, idx)
    n = len(mesh.nodes); ndof = 6 * n
    rows, cols, vals, kl, Ts = [], [], [], [], []
    for e, (a, b) in enumerate(mesh.elems):
        D, t = secs[mesh.elem_member[e]]
        A, I, J = JK.tube_props(D, t)
        p1, p2 = mesh.nodes[a], mesh.nodes[b]
        k = _k_local(np.linalg.norm(p2 - p1), A, I, J)
        T = _rotation(p1, p2)
        kg = T.T @ k @ T
        dofs = np.r_[6 * a:6 * a + 6, 6 * b:6 * b + 6]
        rows.append(np.repeat(dofs, 12)); cols.append(np.tile(dofs, 12)); vals.append(kg.ravel())
        kl.append(k); Ts.append(T)
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof))
    fixed = np.concatenate([np.arange(6 * f, 6 * f + 6) for f in mesh.feet])
    free = np.setdiff1d(np.arange(ndof), fixed)
    lu = spla.splu(K[free][:, free].tocsc())
    sf = np.zeros((len(loads), len(mesh.elems), 4)); reac = np.zeros((len(loads), 3))
    for s, (_, F, _) in enumerate(loads):
        f = F.ravel()
        u = np.zeros(ndof); u[free] = lu.solve(f[free])
        r = K @ u - f
        reac[s] = -r[fixed].reshape(-1, 6)[:, :3].sum(axis=0)    # force carried into the supports
        for e, (a, b) in enumerate(mesh.elems):
            ue = np.r_[u[6 * a:6 * a + 6], u[6 * b:6 * b + 6]]
            fe = kl[e] @ (Ts[e] @ ue)                               # end forces on the element, local
            # internal forces at the midpoint (sign: tension +): average of -f(end1) and +f(end2)
            N = 0.5 * (-fe[0] + fe[6]); T_ = 0.5 * (-fe[3] + fe[9])
            My = 0.5 * (-fe[4] + fe[10]); Mz = 0.5 * (-fe[5] + fe[11])
            sf[s, e] = (N, Mz, My, T_)
    return sf, reac
