"""Ablation arm A5: does a degree-preserving SHUFFLED connectome still taste?

usage: uv run python scripts/shuffled_connectome.py

Control used in connectome studies: keep every neuron, every synapse count and every sign,
keep each neuron's in-degree and out-degree, but randomise who connects to whom. Here the
postsynaptic index of every edge of W is randomly permuted (rows = presynaptic neuron, its
weights and sign stay with it), so out-degree per neuron (row lengths) and in-degree per neuron
(column counts) are preserved exactly; only the wiring pattern is destroyed.

Pokes (MN9 right, 1 s, same channels as every optimiser run), seeds 8000-8002, for the intact
network and 3 independent shuffles (shuffle seeds 1-3):
  sugar 0 | sugar 40 | sugar 80 | sugar 150 | sugar 150 + bitter 150
Question: does the shuffled brain still show "sugar -> feed, + bitter -> refuse"?
Logs every poke (logs/fly_calls_shuffled.jsonl, intact: logs/fly_calls.jsonl convention).
"""
import sys, time
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
import numpy as np
import scipy.sparse as sp
from flyfea.brain.fly import FlyJudge

CONDS = [("sugar 0", {"sugar": 0.0}), ("sugar 40", {"sugar": 40.0}), ("sugar 80", {"sugar": 80.0}),
         ("sugar 150", {"sugar": 150.0}), ("sugar 150 + bitter 150", {"sugar": 150.0, "bitter": 150.0})]
SEEDS = [8000, 8001, 8002]


def shuffle_post(W: sp.csr_matrix, seed: int) -> sp.csr_matrix:
    coo = W.tocoo()
    rng = np.random.default_rng(seed)
    cols = rng.permutation(coo.col)                   # in-degree of every column preserved (multiset of cols)
    S = sp.coo_matrix((coo.data, (coo.row, cols)), shape=W.shape).tocsr()
    S.sum_duplicates()                                # rare duplicate edges merge (synapse counts add)
    return S


if __name__ == "__main__":
    t0 = time.perf_counter()
    fly = FlyJudge(log_path="logs/fly_calls_shuffled.jsonl")
    W0 = fly.net.W
    nets = [("intact", W0)] + [(f"shuffle {k}", shuffle_post(W0, k)) for k in (1, 2, 3)]
    indeg0 = np.diff(W0.tocsc().indptr); outdeg0 = np.diff(W0.indptr)
    print(f"W: {W0.shape[0]:,} neurons, {W0.nnz:,} edges")
    for name, W in nets:
        fly.net.W = W
        fly._cache = {}
        if name != "intact":
            ind = np.diff(W.tocsc().indptr); outd = np.diff(W.indptr)
            print(f"\n{name}: edges {W.nnz:,} (merged duplicates {W0.nnz - W.nnz:,}); out-degree identical: {np.array_equal(outd, outdeg0)}; "
                  f"in-degree max |diff| {np.abs(ind - indeg0).max()} (only from merged duplicates); "
                  f"edges into MN9-R before/after: {W0[:, fly.mn9[0]].nnz}/{W[:, fly.mn9[0]].nnz}")
        else:
            print(f"\n{name}: edges into MN9-R {W0[:, fly.mn9[0]].nnz}")
        for cname, drive in CONDS:
            r = [fly.poke_channels(drive, seed=s, tag=f"p8_shuffle_{name.replace(' ', '')}_{cname.replace(' ', '')}").mn9_r for s in SEEDS]
            print(f"  {cname:24s} MN9-R {np.round(r).astype(int)}  mean {np.mean(r):6.1f} Hz")
    print(f"\n{(time.perf_counter() - t0) / 60:.1f} min")
