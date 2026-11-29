"""Minimal reader for CalculiX .frd result files (ASCII), used to render the B32R display model.

parse(path) -> dict with
  nodes   : {node id: (x, y, z)}
  elems   : list of (elem id, type, [node ids])   (type 4 = 20-node brick, as CalculiX expands B32R beams)
  results : {step: {"DISP": {nid: (ux, uy, uz)}, "STRESS": {nid: (sxx, syy, szz, sxy, syz, szx)}}}
Fixed-width format: node/element ids in 10 characters after the 3-character key, values in 12-character fields.
"""
from __future__ import annotations

from pathlib import Path


def _vals(line: str, start: int, n: int) -> list[float]:
    return [float(line[start + 12 * k:start + 12 * (k + 1)]) for k in range(n)]


def parse(path: Path | str, fields=("DISP", "STRESS")) -> dict:
    nodes, elems, results = {}, [], {}
    lines = Path(path).read_text().splitlines()
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith("    2C"):
            i += 1
            while not lines[i].startswith(" -3"):
                l = lines[i]
                nodes[int(l[3:13])] = tuple(_vals(l, 13, 3))
                i += 1
        elif ln.startswith("    3C"):
            i += 1
            while not lines[i].startswith(" -3"):
                l = lines[i]
                if l.startswith(" -1"):
                    eid, et = int(l[3:13]), int(l[13:18])
                    conn = []
                    i += 1
                    while i < n and lines[i].startswith(" -2"):
                        s = lines[i][3:]
                        conn += [int(s[10 * k:10 * (k + 1)]) for k in range(len(s) // 10) if s[10 * k:10 * (k + 1)].strip()]
                        i += 1
                    elems.append((eid, et, conn))
                    continue
                i += 1
        elif ln.startswith("  100C"):
            step = int(ln[58:63]) if ln[58:63].strip() else len(results) + 1
            name = lines[i + 1][5:13].strip()
            ncomp = int(lines[i + 1][13:18])
            i += 2
            while lines[i].startswith(" -5"):
                i += 1
            data = {}
            while not lines[i].startswith(" -3"):
                l = lines[i]
                if l.startswith(" -1"):
                    data[int(l[3:13])] = tuple(_vals(l, 13, min(ncomp, 6, (len(l.rstrip()) - 13) // 12)))
                i += 1
            if name in fields:
                results.setdefault(step, {})[name] = data
        i += 1
    return {"nodes": nodes, "elems": elems, "results": results}
