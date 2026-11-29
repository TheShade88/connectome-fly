"""Cached, parallel jacket evaluation: idx -> mass, group utilisation, feasibility.

Every real CalculiX (U1) solve is appended to `logs/jacket_solves.jsonl` and reloaded on start,
so baselines and fly runs share one ledger of FEA calls (like `logs/fly_calls*.jsonl`).
`evaluate_many` solves uncached designs in a process pool (CalculiX is an external process;
4 workers on the 6-core laptop).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


LEDGER = Path(__file__).resolve().parents[2] / "logs" / "jacket_solves.jsonl"
# bump when the model or the utilisation check changes; older ledger rows are then ignored
MODEL_VERSION = "v4 U1-orient-fix, load model v2, ISO column check (D60a), brace catalogue 0.24-0.74 (D60c)"
_cache: dict[tuple, dict] = {}
_EX = None                  # persistent process pool: each worker builds the mesh once


def _pool(workers):
    global _EX
    if _EX is None:
        import atexit
        _EX = ProcessPoolExecutor(max_workers=workers)
        atexit.register(_EX.shutdown)
    return _EX
N_REAL = [0]


def _load():
    if _cache or not LEDGER.exists():
        return
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r.get("model") == MODEL_VERSION:
            _cache[tuple(r["idx"])] = r


def _solve(idx):
    from . import ccx_jacket as CJ
    r = CJ.solve_idx(list(idx))
    return {"idx": list(idx), "mass": r.mass, "group_util": r.group_util.round(6).tolist(),
            "util_max": round(r.util_max, 6), "feasible": bool(r.feasible), "wall": round(r.wall, 3),
            "governing": [[int(g[0]), g[1], g[2]] for g in r.governing], "t": time.time()}


def evaluate_many(designs, workers: int = 4, tag: str = "") -> list[dict]:
    _load()
    keys = [tuple(int(v) for v in d) for d in designs]
    todo = sorted({k for k in keys if k not in _cache})
    if todo:
        LEDGER.parent.mkdir(exist_ok=True)
        ex = _pool(workers)
        with open(LEDGER, "a") as fh:
            for res in ex.map(_solve, todo):
                res["tag"] = tag; res["model"] = MODEL_VERSION
                _cache[tuple(res["idx"])] = res
                fh.write(json.dumps(res) + "\n")
                N_REAL[0] += 1
    return [_cache[k] for k in keys]


def evaluate(idx, tag: str = "") -> dict:
    return evaluate_many([idx], tag=tag)[0]


def cached() -> dict:
    _load()
    return _cache
