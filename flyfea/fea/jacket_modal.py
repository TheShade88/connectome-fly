"""First natural frequencies of tower + jacket + RNA.

Independent of CalculiX: stiffness from `frame3d` (same mesh/sections), lumped translational
masses: steel (rho 8500, jacket + tower), marine growth, hydrodynamic added mass of submerged
members (Ca = Cm - 1 = 1.0, sealed members) [OC4 Cm], TP 660 t, RNA 350 t. Rotational inertia
neglected (the RNA's is small for the first fore-aft / side-side bending modes). The visual rotor
beams are massless and are condensed out of the eigenproblem by a tiny mass.
NREL 5 MW soft-stiff window: rotor 6.9-12.1 rpm -> 1P 0.115-0.202 Hz, 3P 0.345-0.605 Hz;
with a 10 % margin f1 must lie in 0.222-0.311 Hz [NREL; margin ASSUMED].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import jacket as JK
from . import jacket_loads as LD
from . import frame3d as F3

WINDOW = (0.202 * 1.1, 0.345 / 1.1)


def stiffness(mesh, idx):
    secs = JK.member_sections(mesh, idx)
    n = len(mesh.nodes); rows, cols, vals = [], [], []
    for e, (a, b) in enumerate(mesh.elems):
        A, I, J = JK.tube_props(*secs[mesh.elem_member[e]])
        p1, p2 = mesh.nodes[a], mesh.nodes[b]
        T = F3._rotation(p1, p2)
        kg = T.T @ F3._k_local(np.linalg.norm(p2 - p1), A, I, J) @ T
        d = np.r_[6 * a:6 * a + 6, 6 * b:6 * b + 6]
        rows.append(np.repeat(d, 12)); cols.append(np.tile(d, 12)); vals.append(kg.ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(6 * n, 6 * n))


def lumped_mass(mesh, idx):
    D, t, kind = LD.element_sections(mesh, idx)
    p1, p2 = mesh.nodes[mesh.elems[:, 0]], mesh.nodes[mesh.elems[:, 1]]
    L = np.linalg.norm(p2 - p1, axis=1); zm = 0.5 * (p1[:, 2] + p2[:, 2])
    A = np.pi * (D**2 - (D - 2 * t)**2) / 4
    m = np.where(np.isin(kind, ["leg", "mudbrace", "xbrace", "tower"]), JK.RHO_STEEL * A * L, 0.0)
    wet = np.isin(kind, ["leg", "mudbrace", "xbrace"]) & (zm < 0)
    mg = wet & (zm <= LD.MG_TOP)
    Dh = np.where(mg, D + 2 * LD.MG_T, D)
    m += np.where(mg, LD.MG_RHO * np.pi * (Dh**2 - D**2) / 4 * L, 0.0)
    m += np.where(wet, LD.RHO_W * 1.0 * np.pi * Dh**2 / 4 * L, 0.0)      # added mass, Ca = 1
    nodal = np.zeros(len(mesh.nodes))
    np.add.at(nodal, mesh.elems[:, 0], 0.5 * m); np.add.at(nodal, mesh.elems[:, 1], 0.5 * m)
    nodal[mesh.tp_node] += LD.M_TP; nodal[mesh.top_node] += LD.M_RNA
    return nodal


def frequencies(mesh, idx, k: int = 4):
    K = stiffness(mesh, idx)
    mn = lumped_mass(mesh, idx)
    mdiag = np.zeros(6 * len(mesh.nodes))
    for d in range(3):
        mdiag[d::6] = np.maximum(mn, 1e-3)
    mdiag[3::6] = mdiag[4::6] = mdiag[5::6] = 1e-3                  # negligible rotary inertia
    fixed = np.concatenate([np.arange(6 * f, 6 * f + 6) for f in mesh.feet])
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    Kf = K[free][:, free].tocsc(); Mf = sp.diags(mdiag[free]).tocsc()
    w2, _ = spla.eigsh(Kf, k=k, M=Mf, sigma=0.0, which="LM")
    return np.sort(np.sqrt(np.abs(w2)) / (2 * np.pi))
