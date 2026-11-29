"""Jacket analysis with STANDARD PrePoMax/CalculiX pipe beams (B32R + SECTION=PIPE), for comparison.

Same nodes (a subset), sections, loads and supports as the U1 analysis in `ccx_jacket`. Each
member is split into `n_b` B32R elements (3-node quadratic) whose nodes are nodes of the U1 mesh:
`per` = U1 elements per B32R element (2 = finest; None = one B32R per member). Loads on U1 nodes
that are not in the B32R mesh are passed to the B32R element's 3 nodes with the quadratic shape
functions (consistent point-load lumping).

Section forces: `*EL FILE, SECTION FORCES` (needs `*NODE FILE, OUTPUT=2D`), read from the .frd
at each B32R element's MIDSIDE node (that node belongs to one element only, so the .frd nodal
averaging does not mix members). Component layout found in the first beam check: SZZ = N (tension +),
SXY = T, SYZ and SZX = the two bending moments, SXX and SYY = shears.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from . import jacket as JK
from . import ccx_jacket as CJ


def b32r_mesh(mesh: JK.Mesh, per: int | None):
    """[(member index, (n0, n_mid, n2), (pos0, pos_mid, pos2) as U1-element indices along the member)]."""
    out = []
    for mi, m in enumerate(mesh.members):
        nodes = [mesh.elems[e, 0] for e in m.elems] + [mesh.elems[m.elems[-1], 1]]
        n_el = len(m.elems)
        n_b = 1 if per is None else max(1, int(round(n_el / per)))
        cuts = sorted({2 * int(round(j * n_el / (2 * n_b))) for j in range(n_b + 1)})
        cuts[-1] = n_el
        for i0, i2 in zip(cuts[:-1], cuts[1:]):
            if (i2 - i0) % 2:                       # keep an existing midside node
                i2 -= 1
            im = (i0 + i2) // 2
            out.append((mi, (nodes[i0], nodes[im], nodes[i2]), (i0, im, i2), nodes[i0:i2 + 1]))
        if out[-1][2][2] != n_el:                   # close a gap left by the parity fix
            i0 = out[-1][2][2]
            out.append((mi, (nodes[i0], nodes[(i0 + n_el) // 2], nodes[n_el]), (i0, (i0 + n_el) // 2, n_el), nodes[i0:]))
    return out


def transfer_loads(mesh, bm, F):
    """Move loads from U1 nodes not in the B32R mesh onto the 3 nodes of their B32R element."""
    keep = {n for _, ns, _, _ in bm for n in ns}
    G = np.zeros_like(F)
    for n in keep:
        G[n] += F[n]
    seen = set(keep)
    for _, (a, c, b), (i0, im, i2), span in bm:
        L = i2 - i0
        for j, n in enumerate(span):
            if n in seen:
                continue
            seen.add(n)
            xi = 2 * j / L - 1                     # -1 .. 1 along the element
            Na, Nc, Nb = 0.5 * xi * (xi - 1), 1 - xi**2, 0.5 * xi * (xi + 1)
            G[a] += Na * F[n]; G[c] += Nc * F[n]; G[b] += Nb * F[n]
    return G


def write_inp(mesh, idx, loads, bm) -> str:
    secs = JK.member_sections(mesh, idx)
    by_set: dict = {}
    for k, (mi, ns, _, _) in enumerate(bm):
        m = mesh.members[mi]
        e = mesh.nodes[m.n2] - mesh.nodes[m.n1]
        key = (m.kind, m.group, m.tower_seg, CJ._orient(e / np.linalg.norm(e)))
        by_set.setdefault(key, (secs[mi], key[3], []))[2].append((k + 1, ns))
    eb, sb = [], []
    for j, (key, (sec, orient, els)) in enumerate(by_set.items()):
        name = f"B{j + 1}"
        eb.append(f"*ELEMENT, TYPE=B32R, ELSET={name}")
        eb += [f"{k}, {a + 1}, {c + 1}, {b + 1}" for k, (a, c, b) in els]
        sb += [f"*BEAM SECTION, ELSET={name}, MATERIAL=S355, SECTION=PIPE", f"{sec[0] / 2:.5f}, {sec[1]:.5f}", orient]
    pb = ["*NODE FILE, OUTPUT=2D", "U", "*EL FILE, SECTION FORCES", "S"]
    moved = [(nm, transfer_loads(mesh, bm, F), info) for nm, F, info in loads]
    return CJ._common(mesh, idx, moved, eb, sb, pb)


def parse_frd(path, n_steps):
    """[{node (1-based): 6 section-force values}] per step, from the STRESS blocks."""
    out, cur = [], None
    for line in open(path):
        if line.startswith(" -4"):
            cur = {} if line.split()[1] == "STRESS" else None
            if cur is not None:
                out.append(cur)
        elif line.startswith(" -1") and cur is not None:
            v = line[13:].rstrip("\n")
            cur[int(line[3:13])] = np.array([float(v[i:i + 12]) for i in range(0, 72, 12)])
        elif line.startswith(" -3"):
            cur = None
    if len(out) != n_steps:
        raise RuntimeError(f"expected {n_steps} STRESS blocks, got {len(out)}")
    return out


def solve_idx(idx, per: int | None = 2, keep: bool = False, workdir: Path | None = None):
    """-> (group_util, util per member, sf mapped onto U1 elements, wall time, number of B32R elements)."""
    t0 = time.perf_counter()
    mesh = CJ.mesh()
    loads = CJ.LD.design_loads(mesh, idx)
    bm = b32r_mesh(mesh, per)
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="b32r_", dir=CJ.RUNS_DIR))
    work.mkdir(parents=True, exist_ok=True)
    try:
        (work / "job.inp").write_text(write_inp(mesh, idx, loads, bm))
        p = subprocess.run([str(CJ.CCX_EXE), "-i", "job"], cwd=work, capture_output=True, text=True, timeout=1200)
        if p.returncode != 0:
            raise RuntimeError(p.stdout[-2000:])
        blocks = parse_frd(work / "job.frd", len(loads))
    finally:
        if not (keep or workdir):
            shutil.rmtree(work, ignore_errors=True)
    # map each B32R midside value onto the U1 elements it spans (N, |M| split as M1 = |M|, M2 = 0, T)
    sf = np.zeros((len(loads), len(mesh.elems), 4))
    for mi, (a, c, b), (i0, im, i2), _ in bm:
        els = mesh.members[mi].elems[i0:i2]
        for s, blk in enumerate(blocks):
            v = blk[c + 1]
            sf[s, els] = (v[2], np.hypot(v[4], v[5]), 0.0, v[3])
    util, gu, _ = CJ.utilisation(mesh, idx, sf, [n for n, _, _ in loads])
    return gu, util, sf, time.perf_counter() - t0, len(bm)
