"""OC4-type 4-leg jacket + tower: parametric geometry, member groups, section catalogue, beam mesh.

Geometry is generated from the Haefele parameters, not the
UpWind node table. Units: m, N, Pa, kg. z = 0 at MSL, mudline z = -50.

Legs sit at 45/135/225/315 deg, so the jacket faces are normal to x and y: a 0 deg load is
face-on, 45 deg is diagonal. X-braces are joined at their crossing (X-joint node), as on OC4.
The transition piece (TP) is a set of very stiff beams from the 4 leg tops to a centre node;
the tower (fixed, not designed) runs from the TP centre to the tower top.

Every member is split into an EVEN number of U1 elements with length <= 0.6 x the reference
diameter of its group (mesh rule from the U1 beam check); the mesh is the same for every design (no
remeshing noise). Pairs of elements form one B32R element in the PrePoMax display twin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --- material (OC4) ------------------------------------------------------------
E, NU, RHO_STEEL = 210e9, 0.3, 8500.0     # rho 8500 includes secondary steel (OC4)
G_MOD = E / (2 * (1 + NU))
FY, GAMMA_M = 355e6, 1.1
F_D = FY / GAMMA_M                          # design strength, Pa
KAPPA = 0.5                                 # shear correction factor, thin tube
# member column check (D60a, ISO 19902 style): resistance factors and effective-length factors
GAMMA_RC, GAMMA_RB, CM = 1.18, 1.05, 0.85
K_EFF = {"leg": 1.0, "mudbrace": 0.8, "xbrace": 0.8}

# --- geometry (Haefele et al. 2018 / OC4) --------------------------------------
WATER_DEPTH = 50.0
Z_MUD, Z_MB, Z_TOP, Z_TP = -50.0, -45.5, 16.0, 20.0
R_FOOT, XI, Q_BAY, N_BAYS = 8.485, 0.67, 0.8, 4
R_HEAD = XI * R_FOOT
LEG_ANGLES = np.deg2rad([45.0, 135.0, 225.0, 315.0])
# tower (fixed, OC4-like; [ASSUMED] dimensions)
Z_TOWER_TOP, Z_HUB = 88.15, 90.55
TOWER_D = (5.6, 4.0)        # base, top
TOWER_T = (0.032, 0.020)
N_TOWER_SEG = 10
MESH_FACTOR = 0.6           # element length <= 0.6 D_ref
# rotor (VISUAL ONLY -- massless, unloaded U1 beams; RNA mass stays lumped, loads stay at
# the tower top, so jacket results are unchanged). NREL 5 MW: rotor radius 63 m, hub radius
# 1.5 m, blade root D 3.54 m, overhang ~5 m upwind (-x), hub height 90.55 m, blade 1 up (OC4).
ROTOR_R, HUB_R, OVERHANG = 63.0, 1.5, 5.0
BLADE_D, BLADE_T = (3.54, 0.5), (0.04, 0.01)     # root, tip (display section)
N_BLADE_SEG = 6
NACELLE_SECTION = (2.5, 0.05)

_h = np.array([Q_BAY**i for i in range(N_BAYS)])
BAY_HEIGHTS = (Z_TOP - Z_MB) * _h / _h.sum()
LEVELS = np.concatenate([[Z_MB], Z_MB + np.cumsum(BAY_HEIGHTS)])   # 5 brace levels, -45.5 .. 16

# --- design groups and catalogues ----------------------------------------------
GROUP_NAMES = ["legs lower", "legs upper", "mud braces",
               "X-braces bay 1", "X-braces bay 2", "X-braces bay 3", "X-braces bay 4"]
N_GROUPS = len(GROUP_NAMES)
LEG_LOWER_TOP = 2            # leg segments below level index 2 (z = LEVELS[2]) are "legs lower"
# 8 tubulars per family, area steps ~x1.37 (D x1.17 at constant D/t); OC4 legs 1.2x0.05 and
# braces 0.8x0.02 sit near index 4-5 / 4.  (D m, t m)
LEG_CAT = [(d, round(d / 25, 3)) for d in (0.60, 0.70, 0.82, 0.96, 1.12, 1.30, 1.52, 1.78)]
# D60c (2026-10-08): brace catalogue shifted down (was D 0.40-1.22 m) because the strength optimum put
# every brace group on the old lower bound even with the ISO column check (D60a).
BRACE_CAT_V1 = [(d, round(d / 40, 3)) for d in (0.40, 0.47, 0.55, 0.65, 0.76, 0.89, 1.04, 1.22)]
BRACE_CAT = [(d, round(d / 40, 3)) for d in (0.24, 0.28, 0.33, 0.39, 0.46, 0.54, 0.63, 0.74)]
GROUP_CAT = [LEG_CAT, LEG_CAT] + [BRACE_CAT] * 5
N_CAT = 8
D_REF = {"leg": LEG_CAT[4][0], "brace": BRACE_CAT[4][0]}
OC4_LIKE = [5, 5, 7, 7, 7, 7, 7]       # legs 1.30x0.052, braces 0.74x0.0185 (OC4: 1.2x0.05 / 0.8x0.02)

TP_SECTION = (3.0, 0.5)    # very stiff "rigid" TP beams (D, t); massless (TP mass lumped)


def tube_props(D: float, t: float) -> tuple[float, float, float]:
    """A, I, J of a circular tube."""
    r_o, r_i = D / 2, D / 2 - t
    A = np.pi * (r_o**2 - r_i**2)
    I = np.pi / 4 * (r_o**4 - r_i**4)
    return A, I, 2 * I


def leg_xy(k: int, z: float) -> np.ndarray:
    """Plan position of leg k at height z (linear batter from mudline to leg top)."""
    r = R_FOOT + (R_HEAD - R_FOOT) * (z - Z_MUD) / (Z_TOP - Z_MUD)
    return np.array([r * np.cos(LEG_ANGLES[k]), r * np.sin(LEG_ANGLES[k])])


@dataclass
class Member:
    n1: int                  # joint ids
    n2: int
    kind: str                # leg | mudbrace | xbrace | tp | tower
    group: int               # design group, -1 = not designed
    length: float = 0.0
    tower_seg: int = -1          # segment index for tower and blade members
    elems: list = field(default_factory=list)


@dataclass
class Mesh:
    nodes: np.ndarray        # (n, 3)
    elems: np.ndarray        # (m, 2) node indices (0-based)
    elem_member: np.ndarray  # (m,) member index
    members: list
    feet: list               # node indices of the 4 leg feet
    tp_node: int
    top_node: int            # tower top
    joint_of: dict           # name -> node index for named joints


def _intersect(p1, p2, q1, q2):
    """Closest point between segments p1-p2 and q1-q2 (they cross in a face plane)."""
    d1, d2, r = p2 - p1, q2 - q1, p1 - q1
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ r, d2 @ r
    s = (b * e - c * d) / (a * c - b * b)
    t = (a * e - b * d) / (a * c - b * b)
    return 0.5 * ((p1 + s * d1) + (q1 + t * d2))


def build_mesh() -> Mesh:
    joints: list[np.ndarray] = []
    names: dict = {}

    def J(name, xyz):
        names[name] = len(joints); joints.append(np.asarray(xyz, float)); return names[name]

    zl = [Z_MUD] + list(LEVELS)                     # leg nodes: foot + 5 brace levels
    for k in range(4):
        for i, z in enumerate(zl):
            J(("leg", k, i), [*leg_xy(k, z), z])
    members: list[Member] = []
    for k in range(4):                                # legs: 5 segments each
        for i in range(len(zl) - 1):
            g = 0 if i < LEG_LOWER_TOP + 1 else 1     # segments 0..2 lower (mudline .. LEVELS[2])
            members.append(Member(names[("leg", k, i)], names[("leg", k, i + 1)], "leg", g))
    for k in range(4):                                # mud braces at LEVELS[0]
        members.append(Member(names[("leg", k, 1)], names[("leg", (k + 1) % 4, 1)], "mudbrace", 2))
    for k in range(4):                                # X-braces, face between leg k and k+1
        a, b = k, (k + 1) % 4
        for bay in range(N_BAYS):
            lo, hi = bay + 1, bay + 2                 # leg node level indices
            pa_lo, pb_hi = joints[names[("leg", a, lo)]], joints[names[("leg", b, hi)]]
            pb_lo, pa_hi = joints[names[("leg", b, lo)]], joints[names[("leg", a, hi)]]
            x = J(("x", k, bay), _intersect(pa_lo, pb_hi, pb_lo, pa_hi))
            for n_end in (names[("leg", a, lo)], names[("leg", b, hi)], names[("leg", b, lo)], names[("leg", a, hi)]):
                members.append(Member(n_end, x, "xbrace", 3 + bay))
    tp = J("tp", [0.0, 0.0, Z_TP])
    for k in range(4):                                # TP: spokes + ring
        members.append(Member(names[("leg", k, len(zl) - 1)], tp, "tp", -1))
        members.append(Member(names[("leg", k, len(zl) - 1)], names[("leg", (k + 1) % 4, len(zl) - 1)], "tp", -1))
    zt = np.linspace(Z_TP, Z_TOWER_TOP, N_TOWER_SEG + 1)
    prev = tp
    for s in range(N_TOWER_SEG):
        nxt = J(("tower", s + 1), [0.0, 0.0, zt[s + 1]])
        members.append(Member(prev, nxt, "tower", -1, tower_seg=s)); prev = nxt
    top = prev
    # rotor (visual only): nacelle tower top -> hub, 3 blades in the y-z plane, blade 1 up
    hub = J("hub", [-OVERHANG, 0.0, Z_HUB])
    members.append(Member(top, hub, "nacelle", -1))
    for b in range(3):
        ang = np.deg2rad(90.0 + 120.0 * b)
        u = np.array([0.0, np.cos(ang), np.sin(ang)])
        rs = np.linspace(HUB_R, ROTOR_R, N_BLADE_SEG + 1)
        prev = hub
        for s in range(N_BLADE_SEG):
            nxt = J(("blade", b, s + 1), np.array([-OVERHANG, 0.0, Z_HUB]) + rs[s + 1] * u)
            members.append(Member(prev, nxt, "blade", -1, tower_seg=s)); prev = nxt

    # mesh
    nodes = list(joints)
    elems, elem_member = [], []
    for mi, m in enumerate(members):
        p1, p2 = joints[m.n1], joints[m.n2]
        m.length = float(np.linalg.norm(p2 - p1))
        if m.kind in ("tp", "nacelle"):
            n_el = 2
        elif m.kind == "blade":
            n_el = 4                                   # visual only
        else:
            d_ref = tower_section(m.tower_seg)[0] if m.kind == "tower" else D_REF["leg" if m.kind == "leg" else "brace"]
            n_el = int(np.ceil(m.length / (MESH_FACTOR * d_ref)))
            n_el += n_el % 2                          # even, for the B32R display twin
        ids = [m.n1]
        for s in range(1, n_el):
            nodes.append(p1 + (p2 - p1) * s / n_el); ids.append(len(nodes) - 1)
        ids.append(m.n2)
        for e in range(n_el):
            m.elems.append(len(elems)); elems.append((ids[e], ids[e + 1])); elem_member.append(mi)
    feet = [names[("leg", k, 0)] for k in range(4)]
    return Mesh(np.array(nodes), np.array(elems), np.array(elem_member), members, feet, tp, top, names)


def tower_section(seg: int) -> tuple[float, float]:
    f = (seg + 0.5) / N_TOWER_SEG
    return TOWER_D[0] + f * (TOWER_D[1] - TOWER_D[0]), TOWER_T[0] + f * (TOWER_T[1] - TOWER_T[0])


def member_sections(mesh: Mesh, idx) -> list[tuple[float, float]]:
    """(D, t) per member for a design idx (one catalogue index per group)."""
    out = []
    for m in mesh.members:
        if m.group >= 0:
            out.append(GROUP_CAT[m.group][int(idx[m.group])])
        elif m.kind == "tower":
            out.append(tower_section(m.tower_seg))
        elif m.kind == "blade":
            f = (m.tower_seg + 0.5) / N_BLADE_SEG
            out.append((BLADE_D[0] + f * (BLADE_D[1] - BLADE_D[0]), BLADE_T[0] + f * (BLADE_T[1] - BLADE_T[0])))
        elif m.kind == "nacelle":
            out.append(NACELLE_SECTION)
        else:
            out.append(TP_SECTION)
    return out


def design_mass(mesh: Mesh, idx) -> float:
    """Steel mass of the designed jacket members (legs + braces), kg, rho 8500."""
    secs = member_sections(mesh, idx)
    return float(sum(RHO_STEEL * tube_props(*secs[i])[0] * m.length
                     for i, m in enumerate(mesh.members) if m.group >= 0))
