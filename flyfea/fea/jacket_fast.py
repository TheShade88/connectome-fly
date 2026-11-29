"""Fast exact jacket analysis for exhaustive checks (used to check every lighter jacket design).

Same model as `frame3d` (textbook Timoshenko beams on the CalculiX mesh) and the same loads as
`jacket_loads.design_loads`, reorganised so one design costs milliseconds:

* Static condensation. 2,752 of the 2,819 mesh nodes lie inside a single member. For every member and
  every catalogue entry, the member's interior DOFs are condensed onto its joint DOFs once
  (S = Kjj - Kji Kii^-1 Kij, C = -Kji Kii^-1). A design is then a dense system over the 67 joints
  (about 380 free DOFs). Interior displacements are recovered member by member: ui = Kii^-1 (fi - Kij uj).
  This is exact (no approximation beyond floating point).
* Loads. Morison force on an element is D_h P + D_h^2 Q, where P and Q (per element, load step and
  wave phase) do not depend on the design. The phase of maximum base shear is chosen exactly as in
  `jacket_loads.morison` (first maximum of |base shear| over 36 phases). Self-weight, marine growth and
  buoyancy per element are precomputed per catalogue entry.
* Utilisation: `ccx_jacket.utilisation` on the section forces, unchanged.

`FastJacket().group_util(idx)` -> (group utilisation (7,), util_max). Verified against
`frame3d.solve` + `ccx_jacket.utilisation` in scripts/jacket_fast_check.py.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

from . import ccx_jacket as CJ
from . import frame3d as F3
from . import jacket as JK
from . import jacket_loads as LD


class FastJacket:
    def __init__(self):
        m = self.m = CJ.mesh()
        n_nodes = len(m.nodes)
        E = len(m.elems)
        self.steps = LD.steps()
        self.names = [f"{lc.name} {dr:.0f}deg" for lc, dr in self.steps]

        # --- joints and member interiors
        owner = np.zeros(n_nodes, dtype=int)
        mem_nodes = [set() for _ in m.members]
        for e, (a, b) in enumerate(m.elems):
            mem_nodes[m.elem_member[e]].update((int(a), int(b)))
        for ns in mem_nodes:
            for n in ns:
                owner[n] += 1
        special = set(int(f) for f in m.feet) | {int(m.tp_node), int(m.top_node)}
        is_joint = (owner > 1) | np.isin(np.arange(n_nodes), list(special))
        self.joints = np.flatnonzero(is_joint)
        jpos = -np.ones(n_nodes, dtype=int); jpos[self.joints] = np.arange(len(self.joints))
        fixed_j = set(int(jpos[f]) for f in m.feet)
        free_j = [j for j in range(len(self.joints)) if j not in fixed_j]
        self.jdof_free = np.concatenate([np.arange(6 * j, 6 * j + 6) for j in free_j])
        self.n_jdof = 6 * len(self.joints)
        self.jpos = jpos

        # --- element geometry, rotation
        p1, p2 = m.nodes[m.elems[:, 0]], m.nodes[m.elems[:, 1]]
        self.L = np.linalg.norm(p2 - p1, axis=1)
        self.T = np.array([F3._rotation(a, b) for a, b in zip(p1, p2)])          # (E, 12, 12)
        self.groups = np.array([m.members[mi].group for mi in m.elem_member])

        # --- per member: node lists, local DOF maps
        self.members = []
        for mi, mem in enumerate(m.members):
            els = np.flatnonzero(m.elem_member == mi)
            nodes = sorted(mem_nodes[mi])
            jn = [n for n in nodes if is_joint[n]]
            inn = [n for n in nodes if not is_joint[n]]
            order = jn + inn
            loc = {n: k for k, n in enumerate(order)}
            nj, ni = 6 * len(jn), 6 * len(inn)
            gdof_j = np.concatenate([np.arange(6 * jpos[n], 6 * jpos[n] + 6) for n in jn])
            el_dofs = np.array([np.r_[6 * loc[a]:6 * loc[a] + 6, 6 * loc[b]:6 * loc[b] + 6] for a, b in m.elems[els]])
            self.members.append({"mi": mi, "group": mem.group, "els": els, "jn": jn, "inn": np.array(inn, dtype=int),
                                 "nj": nj, "ni": ni, "gdof_j": gdof_j, "el_dofs": el_dofs, "entries": {}})

        # --- per member and catalogue entry: section props, condensation, local element stiffness
        def sections(group, entry):
            idx = [0] * JK.N_GROUPS
            if group >= 0:
                idx[group] = entry
            return JK.member_sections(m, idx)

        for mb in self.members:
            entries = range(JK.N_CAT) if mb["group"] >= 0 else [0]
            for i in entries:
                secs = sections(mb["group"], i)
                D, t = secs[mb["mi"]]
                A, I, J = JK.tube_props(D, t)
                ndof = mb["nj"] + mb["ni"]
                K = np.zeros((ndof, ndof)); kl = []
                for e, d in zip(mb["els"], mb["el_dofs"]):
                    k = F3._k_local(self.L[e], A, I, J)
                    K[np.ix_(d, d)] += self.T[e].T @ k @ self.T[e]
                    kl.append(k)
                nj = mb["nj"]
                Kjj, Kji, Kij, Kii = K[:nj, :nj], K[:nj, nj:], K[nj:, :nj], K[nj:, nj:]
                if mb["ni"]:
                    Kii_inv = np.linalg.inv(Kii)
                    S = Kjj - Kji @ Kii_inv @ Kij
                    C = -Kji @ Kii_inv
                else:
                    Kii_inv = np.zeros((0, 0)); S = Kjj; C = np.zeros((nj, 0))
                B = np.einsum("eij,ejk->eik", np.array(kl), self.T[mb["els"]])        # element end forces = B ue
                mb["entries"][i] = {"S": S, "C": C, "Kii_inv": Kii_inv, "Kij": Kij, "B": B, "D": D, "t": t,
                                    "KiiKij": Kii_inv @ Kij if mb["ni"] else None}

        # --- loads: permanent element fz per entry; Morison P, Q per step and phase
        mid = 0.5 * (p1 + p2)
        e_dir = (p2 - p1) / self.L[:, None]
        kind = np.array([m.members[mi].kind for mi in m.elem_member])
        self.kind = kind
        wet_kind = np.isin(kind, ["leg", "mudbrace", "xbrace"])
        self.mg_zone = wet_kind & (mid[:, 2] < 0) & (mid[:, 2] <= LD.MG_TOP)
        self.wet_perm = wet_kind & (mid[:, 2] < 0)
        self.massless = np.isin(kind, ["tp", "nacelle", "blade"])
        self.mid = mid
        # Morison kinematics (design independent)
        self.morP, self.morQ, self.morJK, self.dvec = [], [], [], []
        for lc, dr in self.steps:
            jk = wet_kind & (mid[:, 2] < lc.H)
            d = JK.WATER_DEPTH
            k, w = LD.wave_number(lc.T), 2 * np.pi / lc.T
            dvec = np.array([np.cos(np.deg2rad(dr)), np.sin(np.deg2rad(dr)), 0.0])
            mm, ee, LL = mid[jk], e_dir[jk], self.L[jk]
            s = mm @ dvec
            Ps, Qs = [], []
            for ph in np.linspace(0, 2 * np.pi, LD.N_PHASES, endpoint=False):
                th = k * s - ph
                eta = lc.H / 2 * np.cos(th)
                wet = mm[:, 2] <= eta
                zs = (mm[:, 2] + d) * d / (d + eta) - d
                ch, sh = np.cosh(k * (zs + d)) / np.sinh(k * d), np.sinh(k * (zs + d)) / np.sinh(k * d)
                u = w * lc.H / 2 * ch * np.cos(th) + LD.CURRENT_U0 * np.clip((zs + d) / d, 0, None)**(1 / 7)
                wz = w * lc.H / 2 * sh * np.sin(th)
                ax = w**2 * lc.H / 2 * ch * np.sin(th)
                az = -w**2 * lc.H / 2 * sh * np.cos(th)
                v = u[:, None] * dvec + wz[:, None] * np.array([0, 0, 1.0])
                a = ax[:, None] * dvec + az[:, None] * np.array([0, 0, 1.0])
                vn = v - (np.einsum("ij,ij->i", v, ee))[:, None] * ee
                an = a - (np.einsum("ij,ij->i", a, ee))[:, None] * ee
                Ps.append((0.5 * LD.RHO_W * LD.CD * np.linalg.norm(vn, axis=1))[:, None] * vn * (LL * wet)[:, None])
                Qs.append((LD.RHO_W * LD.CM * np.pi / 4) * an * (LL * wet)[:, None])
            self.morP.append(np.array(Ps)); self.morQ.append(np.array(Qs)); self.morJK.append(jk); self.dvec.append(dvec)
        # fixed environmental part (tower wind, thrust, torque) and point loads, per step
        idx0 = [0] * JK.N_GROUPS
        self.F_env_fixed = []
        for lc, dr in self.steps:
            F = np.zeros((n_nodes, 6))
            dvec = np.array([np.cos(np.deg2rad(dr)), np.sin(np.deg2rad(dr)), 0.0])
            D0, _, _ = LD.element_sections(m, idx0)
            tw = kind == "tower"
            v = lc.v_hub * np.clip(mid[:, 2] / JK.Z_HUB, 0, None)**LD.ALPHA_WIND
            f_wind = np.where(tw, 0.5 * LD.RHO_AIR * LD.CD_TOWER * D0 * v**2 * self.L, 0.0)
            F[:, :3] += LD._lump(n_nodes, m.elems, f_wind[:, None] * dvec)
            top = m.top_node
            F[top, :3] += lc.thrust * dvec
            F[top, 3:] += np.cross([0, 0, JK.Z_HUB - JK.Z_TOWER_TOP], lc.thrust * dvec)
            F[top, 3:] += lc.torque * dvec
            self.F_env_fixed.append(F)
        self.n_nodes = n_nodes
        # lumping (half of each element force to each end node) as a sparse matrix, and projected Morison terms
        r = np.r_[m.elems[:, 0], m.elems[:, 1]]; c = np.r_[np.arange(E), np.arange(E)]
        self.Lump = sp.csr_matrix((np.full(2 * E, 0.5), (r, c)), shape=(n_nodes, E))
        self.Pd = [P @ dv for P, dv in zip(self.morP, self.dvec)]
        self.Qd = [Q @ dv for Q, dv in zip(self.morQ, self.dvec)]
        self.jrows = (6 * self.joints[:, None] + np.arange(6)).ravel()
        self._frfr = np.ix_(self.jdof_free, self.jdof_free)
        for mb in self.members:
            mb["irows"] = (6 * mb["inn"][:, None] + np.arange(6)).ravel() if mb["ni"] else None
            mb["gg"] = np.ix_(mb["gdof_j"], mb["gdof_j"])

    # ------------------------------------------------------------------ per design
    def _element_D_t(self, idx):
        D = np.empty(len(self.L)); t = np.empty(len(self.L))
        for mb in self.members:
            ent = mb["entries"][idx[mb["group"]] if mb["group"] >= 0 else 0]
            D[mb["els"]] = ent["D"]; t[mb["els"]] = ent["t"]
        return D, t

    def loads(self, idx) -> list[np.ndarray]:
        m = self.m
        D, t = self._element_D_t(idx)
        A = np.pi * (D**2 - (D - 2 * t)**2) / 4
        steel = np.where(self.massless, 0.0, JK.RHO_STEEL) * A * self.L * LD.G_ACC
        D_h = np.where(self.mg_zone, D + 2 * LD.MG_T, D)
        mg_w = np.where(self.mg_zone, LD.MG_RHO * np.pi * (D_h**2 - D**2) / 4 * self.L * LD.G_ACC, 0.0)
        buoy = np.where(self.wet_perm, LD.RHO_W * np.pi * D_h**2 / 4 * self.L * LD.G_ACC, 0.0)
        fz = -steel - mg_w + buoy
        G = np.zeros((self.n_nodes, 6))
        G[:, 2] = self.Lump @ fz
        G[m.tp_node, 2] -= LD.M_TP * LD.G_ACC
        G[m.top_node, 2] -= LD.M_RNA * LD.G_ACC
        out = []
        for s, (lc, dr) in enumerate(self.steps):
            jk = self.morJK[s]
            Dm = D[jk]
            Dh = np.where(self.mid[jk, 2] <= LD.MG_TOP, Dm + 2 * LD.MG_T, Dm)
            bs = self.Pd[s] @ Dh + self.Qd[s] @ (Dh**2)
            ph = int(np.argmax(np.abs(bs)))
            f = Dh[:, None] * self.morP[s][ph] + (Dh**2)[:, None] * self.morQ[s][ph]
            f_all = np.zeros((len(self.L), 3)); f_all[jk] = f
            Fe = self.F_env_fixed[s].copy()
            Fe[:, :3] += self.Lump @ f_all
            out.append(LD.GAMMA_G * G + LD.GAMMA_E * Fe)
        return out

    def section_forces(self, idx, loads=None) -> np.ndarray:
        F = loads if loads is not None else self.loads(idx)
        NS = len(F)
        Fn = np.stack([f.reshape(-1) for f in F], axis=1)                 # (6n, NS)
        K = np.zeros((self.n_jdof, self.n_jdof))
        R = np.zeros((self.n_jdof, NS))
        per = []
        for mb in self.members:
            ent = mb["entries"][idx[mb["group"]] if mb["group"] >= 0 else 0]
            g = mb["gdof_j"]
            K[mb["gg"]] += ent["S"]
            if mb["ni"]:
                fi = Fn[mb["irows"]]                                          # (ni, NS)
                R[g] += ent["C"] @ fi
            else:
                fi = None
            per.append((mb, ent, fi))
        R += Fn[self.jrows]
        fr = self.jdof_free
        uj = np.zeros((self.n_jdof, NS))
        uj[fr] = cho_solve(cho_factor(K[self._frfr], check_finite=False), R[fr], check_finite=False)
        sf = np.zeros((NS, len(self.L), 4))
        for mb, ent, fi in per:
            ujm = uj[mb["gdof_j"]]
            if mb["ni"]:
                ui = ent["Kii_inv"] @ fi - ent["KiiKij"] @ ujm
                um = np.vstack([ujm, ui])
            else:
                um = ujm
            ue = um[mb["el_dofs"]]                                          # (n_el, 12, NS)
            fe = np.matmul(ent["B"], ue)
            N = 0.5 * (-fe[:, 0] + fe[:, 6]); T_ = 0.5 * (-fe[:, 3] + fe[:, 9])
            My = 0.5 * (-fe[:, 4] + fe[:, 10]); Mz = 0.5 * (-fe[:, 5] + fe[:, 11])
            sf[:, mb["els"], 0] = N.T; sf[:, mb["els"], 1] = Mz.T; sf[:, mb["els"], 2] = My.T; sf[:, mb["els"], 3] = T_.T
        return sf

    def _prepare_screen(self):
        """Per design member and entry: section values used by the utilisation check (as ccx_jacket.utilisation)."""
        m = self.m
        self.design_members = [mb for mb in self.members if mb["group"] >= 0]
        # check legs first (they govern most failing designs), then braces
        self.design_members.sort(key=lambda mb: (mb["group"] not in (0, 1), mb["group"]))
        for mb in self.design_members:
            mem = m.members[mb["mi"]]
            mb["KL"] = JK.K_EFF[mem.kind] * mem.length
            for i, ent in mb["entries"].items():
                A, I, _ = JK.tube_props(ent["D"], ent["t"])
                ent["A"], ent["I"], ent["W"] = A, I, I / (ent["D"] / 2)
            # element positions of this member inside m.members[mi].elems order (utilisation uses m.elems order)
            pos = {e: k for k, e in enumerate(mb["els"])}
            mb["uorder"] = np.array([pos[e] for e in mem.elems])
        self._screen_ready = True

    def screen(self, idx, thr: float = 1.02):
        """Early-exit feasibility screen. Returns (status, value):
        ("fail", u) as soon as one design member has utilisation u > thr; otherwise ("near", group_util array)
        with the full group utilisation (to be confirmed in CalculiX when util_max <= thr)."""
        if not getattr(self, "_screen_ready", False):
            self._prepare_screen()
        F = self.loads(idx)
        NS = len(F)
        Fn = np.stack([f.reshape(-1) for f in F], axis=1)
        K = np.zeros((self.n_jdof, self.n_jdof)); R = np.zeros((self.n_jdof, NS))
        ents = {}
        for mb in self.members:
            ent = mb["entries"][idx[mb["group"]] if mb["group"] >= 0 else 0]
            K[mb["gg"]] += ent["S"]
            if mb["ni"]:
                R[mb["gdof_j"]] += ent["C"] @ Fn[mb["irows"]]
            ents[mb["mi"]] = ent
        R += Fn[self.jrows]
        fr = self.jdof_free
        uj = np.zeros((self.n_jdof, NS))
        uj[fr] = cho_solve(cho_factor(K[self._frfr], check_finite=False), R[fr], check_finite=False)
        gu = np.zeros(JK.N_GROUPS)
        for mb in self.design_members:
            ent = ents[mb["mi"]]
            ujm = uj[mb["gdof_j"]]
            um = np.vstack([ujm, ent["Kii_inv"] @ Fn[mb["irows"]] - ent["KiiKij"] @ ujm]) if mb["ni"] else ujm
            fe = np.matmul(ent["B"], um[mb["el_dofs"]])[mb["uorder"]]           # (n_el, 12, NS)
            N = 0.5 * (-fe[:, 0] + fe[:, 6]).T                                  # (NS, n_el)
            M = np.hypot(0.5 * (-fe[:, 5] + fe[:, 11]), 0.5 * (-fe[:, 4] + fe[:, 10])).T
            A, I, W = ent["A"], ent["I"], ent["W"]
            stress = np.abs(N) / (A * JK.F_D) + M / (W * JK.F_D)
            sig_c = np.clip(-N, 0, None).max(axis=1) / A
            sig_b = M.max(axis=1) / W
            buck = CJ.column_check(sig_c, sig_b, A, I, mb["KL"])
            u = float(np.maximum(stress, buck[:, None]).max())
            if u > thr:
                return "fail", u
            gu[mb["group"]] = max(gu[mb["group"]], u)
        return "near", gu

    def group_util(self, idx):
        sf = self.section_forces(idx)
        _, gu, _ = CJ.utilisation(self.m, list(idx), sf, self.names)
        return gu, float(gu.max())
