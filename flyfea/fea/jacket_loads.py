"""Load model v2 for the jacket.

CalculiX cannot compute wave kinematics or Morison forces, so every load here is computed in
Python and handed to CalculiX as nodal forces/moments on the U1 mesh (quasi-static design-wave
method). Element loads are lumped half to each end node.

Tags: [OC4] Vorpahl & Popko 2013 OC4 load-case document; [NREL] NREL 5 MW definition;
[ASSUMED] typical value chosen for this demonstrator.

Load cases (wind and waves co-directional, D2 = 0 and 45 deg):
  LC1 operating extreme (DLC 1.6-like) and LC2 parked storm (DLC 6.1-like).
Design load = 1.0 x permanent + 1.35 x environmental (IEC 61400-3 / DNV-ST-0126 normal ULS).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import jacket as JK

G_ACC, RHO_W, RHO_AIR = 9.81, 1025.0, 1.225
GAMMA_G, GAMMA_E = 1.0, 1.35
CD, CM = 1.0, 2.0                         # [OC4] Morison coefficients
MG_T, MG_RHO, MG_TOP = 0.10, 1325.0, 2.0  # [ASSUMED] marine growth 100 mm, 1325 kg/m3, MSL+2 m .. mudline
M_TP, M_RNA = 660e3, 350e3                # [ASSUMED] TP (OC4 concrete TP order) / [NREL] RNA
CD_TOWER, ALPHA_WIND = 0.7, 0.14          # [ASSUMED] tower drag; [OC4] shear exponent 0.14
CURRENT_U0 = 1.0                          # [ASSUMED] surface current, m/s, 1/7 power law


@dataclass
class LoadCase:
    name: str
    H: float          # design wave height, m
    T: float          # wave period, s
    thrust: float     # characteristic rotor thrust at the hub, N
    torque: float     # rotor torque reaction, N m (about the rotor axis)
    v_hub: float      # 10-min wind at hub height for tower drag, m/s


LOAD_CASES = [
    # [NREL] rated thrust ~0.8 MN x gust 1.35 [ASSUMED]; torque 5 MW / (12.1 rpm) ~ 4 MN m [NREL];
    # severe sea state H ~ 12 m, T 11 s [ASSUMED]
    LoadCase("LC1 operating", H=12.0, T=11.0, thrust=0.8e6 * 1.35, torque=4.0e6, v_hub=11.4),
    # parked rotor drag 0.4 MN [ASSUMED]; 50-yr wave H = 1.86 x Hs50 9.5 m ~ 18 m, T 13 s [ASSUMED];
    # 50 m/s reference wind (IEC class I) [ASSUMED]
    LoadCase("LC2 parked storm", H=18.0, T=13.0, thrust=0.4e6, torque=0.0, v_hub=50.0),
]
DIRECTIONS_DEG = (0.0, 45.0)
N_PHASES = 36


def steps() -> list[tuple[LoadCase, float]]:
    return [(lc, d) for lc in LOAD_CASES for d in DIRECTIONS_DEG]


def wave_number(T: float, d: float = JK.WATER_DEPTH) -> float:
    w = 2 * np.pi / T
    k = w**2 / G_ACC
    for _ in range(50):                       # Newton on w^2 = g k tanh(k d)
        f = G_ACC * k * np.tanh(k * d) - w**2
        k -= f / (G_ACC * np.tanh(k * d) + G_ACC * k * d / np.cosh(k * d)**2)
    return k


def _elem_geometry(mesh: JK.Mesh):
    p1, p2 = mesh.nodes[mesh.elems[:, 0]], mesh.nodes[mesh.elems[:, 1]]
    L = np.linalg.norm(p2 - p1, axis=1)
    return 0.5 * (p1 + p2), (p2 - p1) / L[:, None], L


def _lump(n_nodes: int, elems: np.ndarray, f_elem: np.ndarray) -> np.ndarray:
    """Element force vectors (m, 3) -> nodal (n, 3), half to each end."""
    out = np.zeros((n_nodes, 3))
    np.add.at(out, elems[:, 0], 0.5 * f_elem)
    np.add.at(out, elems[:, 1], 0.5 * f_elem)
    return out


def element_sections(mesh: JK.Mesh, idx):
    secs = JK.member_sections(mesh, idx)
    D = np.array([secs[m][0] for m in mesh.elem_member])
    t = np.array([secs[m][1] for m in mesh.elem_member])
    kind = np.array([mesh.members[m].kind for m in mesh.elem_member])
    return D, t, kind


def permanent(mesh: JK.Mesh, idx) -> np.ndarray:
    """Self-weight (jacket + tower), TP and RNA weight, marine growth weight, buoyancy. (n, 6)."""
    mid, e, L = _elem_geometry(mesh)
    D, t, kind = element_sections(mesh, idx)
    A = np.pi * (D**2 - (D - 2 * t)**2) / 4
    massless = np.isin(kind, ["tp", "nacelle", "blade"])                 # TP mass lumped; rotor visual only
    steel = np.where(massless, 0.0, JK.RHO_STEEL) * A * L * G_ACC
    wet = np.isin(kind, ["leg", "mudbrace", "xbrace"]) & (mid[:, 2] < 0)
    mg_zone = wet & (mid[:, 2] <= MG_TOP)
    D_h = np.where(mg_zone, D + 2 * MG_T, D)
    mg_w = np.where(mg_zone, MG_RHO * np.pi * (D_h**2 - D**2) / 4 * L * G_ACC, 0.0)
    buoy = np.where(wet, RHO_W * np.pi * D_h**2 / 4 * L * G_ACC, 0.0)   # sealed members [ASSUMED]
    fz = -steel - mg_w + buoy
    F = np.zeros((len(mesh.nodes), 6))
    F[:, :3] = _lump(len(mesh.nodes), mesh.elems, np.c_[0 * fz, 0 * fz, fz])
    F[mesh.tp_node, 2] -= M_TP * G_ACC
    F[mesh.top_node, 2] -= M_RNA * G_ACC
    return F


def morison(mesh: JK.Mesh, idx, lc: LoadCase, dir_deg: float) -> tuple[np.ndarray, float, float]:
    """Wave + current nodal forces (n, 3) at the phase of maximum base shear; returns (F, base shear, phase)."""
    mid, e, L = _elem_geometry(mesh)
    D, t, kind = element_sections(mesh, idx)
    jk = np.isin(kind, ["leg", "mudbrace", "xbrace"]) & (mid[:, 2] < lc.H)
    mid, e, L, D = mid[jk], e[jk], L[jk], D[jk]
    D_h = np.where(mid[:, 2] <= MG_TOP, D + 2 * MG_T, D)
    d = JK.WATER_DEPTH
    k, w = wave_number(lc.T), 2 * np.pi / lc.T
    dvec = np.array([np.cos(np.deg2rad(dir_deg)), np.sin(np.deg2rad(dir_deg)), 0.0])
    s = mid @ dvec
    best = (None, -1.0, 0.0)
    for ph in np.linspace(0, 2 * np.pi, N_PHASES, endpoint=False):
        th = k * s - ph
        eta = lc.H / 2 * np.cos(th)
        wet = mid[:, 2] <= eta
        zs = (mid[:, 2] + d) * d / (d + eta) - d                     # Wheeler stretching
        ch, sh = np.cosh(k * (zs + d)) / np.sinh(k * d), np.sinh(k * (zs + d)) / np.sinh(k * d)
        u = w * lc.H / 2 * ch * np.cos(th) + CURRENT_U0 * np.clip((zs + d) / d, 0, None)**(1 / 7)
        wz = w * lc.H / 2 * sh * np.sin(th)
        ax = w**2 * lc.H / 2 * ch * np.sin(th)
        az = -w**2 * lc.H / 2 * sh * np.cos(th)
        v = u[:, None] * dvec + wz[:, None] * np.array([0, 0, 1.0])
        a = ax[:, None] * dvec + az[:, None] * np.array([0, 0, 1.0])
        vn = v - (np.einsum("ij,ij->i", v, e))[:, None] * e
        an = a - (np.einsum("ij,ij->i", a, e))[:, None] * e
        f = (0.5 * RHO_W * CD * D_h * np.linalg.norm(vn, axis=1))[:, None] * vn \
            + (RHO_W * CM * np.pi * D_h**2 / 4)[:, None] * an
        f *= (L * wet)[:, None]
        bs = float(f.sum(axis=0) @ dvec)
        if abs(bs) > best[1]:
            best = (f, abs(bs), ph)
    f_all = np.zeros((len(mesh.elems), 3)); f_all[jk] = best[0]
    return _lump(len(mesh.nodes), mesh.elems, f_all), best[1], best[2]


def environmental(mesh: JK.Mesh, idx, lc: LoadCase, dir_deg: float) -> tuple[np.ndarray, dict]:
    """Characteristic environmental nodal loads (n, 6): waves + current, tower wind, thrust, torque."""
    F = np.zeros((len(mesh.nodes), 6))
    fw, base_shear, phase = morison(mesh, idx, lc, dir_deg)
    F[:, :3] += fw
    dvec = np.array([np.cos(np.deg2rad(dir_deg)), np.sin(np.deg2rad(dir_deg)), 0.0])
    mid, e, L = _elem_geometry(mesh)
    D, t, kind = element_sections(mesh, idx)
    tw = kind == "tower"
    v = lc.v_hub * np.clip(mid[:, 2] / JK.Z_HUB, 0, None)**ALPHA_WIND
    f_wind = np.where(tw, 0.5 * RHO_AIR * CD_TOWER * D * v**2 * L, 0.0)
    F[:, :3] += _lump(len(mesh.nodes), mesh.elems, f_wind[:, None] * dvec)
    top = mesh.top_node
    F[top, :3] += lc.thrust * dvec
    F[top, 3:] += np.cross([0, 0, JK.Z_HUB - JK.Z_TOWER_TOP], lc.thrust * dvec)   # hub offset
    F[top, 3:] += lc.torque * dvec                                               # rotor torque about rotor axis
    info = {"wave_base_shear": base_shear, "wave_phase_deg": float(np.rad2deg(phase)),
            "tower_wind": float(f_wind.sum()), "thrust": lc.thrust}
    return F, info


def design_loads(mesh: JK.Mesh, idx) -> list[tuple[str, np.ndarray, dict]]:
    """Factored nodal loads for every step: [(name, F (n, 6), info)]."""
    G = permanent(mesh, idx)
    out = []
    for lc, dr in steps():
        Fe, info = environmental(mesh, idx, lc, dr)
        out.append((f"{lc.name} {dr:.0f}deg", GAMMA_G * G + GAMMA_E * Fe, info))
    return out
