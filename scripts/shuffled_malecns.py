"""Does a degree-preserving SHUFFLED MaleCNS still taste? (the male twin of shuffled_connectome.py)

usage: python scripts/shuffled_malecns.py

Same control as `shuffled_connectome.py` ( FlyWire: MN9 0 Hz for every input on all 3
shuffles): the postsynaptic index of every edge of W is permuted, so each neuron keeps its
out-degree, in-degree (up to merged duplicates), synapse counts and signs; only who-connects-to-whom
is destroyed. MaleCNS network as in docs/malecns.md (FlyWire-equivalent counts, readout MN9_L).
Pokes (1 s), seeds 8000-8002, intact + shuffles 1-3:
  sugar 0 | 80 | 150 | 200 | sugar 200 + bitter 200
Logs every poke to logs/fly_calls_malecns_shuffled.jsonl.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
import numpy as np                                   # noqa: E402
import scipy.sparse as sp                            # noqa: E402
from flyfea.brain.fly import FlyJudge                      # noqa: E402

CONDS = [("sugar 0", {"sugar": 0.0}), ("sugar 80", {"sugar": 80.0}), ("sugar 150", {"sugar": 150.0}),
         ("sugar 200", {"sugar": 200.0}), ("sugar 200 + bitter 200", {"sugar": 200.0, "bitter": 200.0})]
SEEDS = [8000, 8001, 8002]


def shuffle_post(W: sp.csr_matrix, seed: int) -> sp.csr_matrix:
    coo = W.tocoo()
    rng = np.random.default_rng(seed)
    cols = rng.permutation(coo.col)
    S = sp.coo_matrix((coo.data, (coo.row, cols)), shape=W.shape).tocsr()
    S.sum_duplicates()
    return S


if __name__ == "__main__":
    t0 = time.perf_counter()
    fly = FlyJudge(log_path=ROOT / "logs" / "fly_calls_malecns_shuffled.jsonl", connectome="malecns")
    W0 = fly.net.W
    ro = fly.mn9[1]                                   # readout MN9_L
    nets = [("intact", W0)] + [(f"shuffle {k}", shuffle_post(W0, k)) for k in (1, 2, 3)]
    indeg0 = np.diff(W0.tocsc().indptr); outdeg0 = np.diff(W0.indptr)
    print(f"MaleCNS W: {W0.shape[0]:,} neurons, {W0.nnz:,} edges")
    for name, W in nets:
        fly.net.W = W
        fly._cache = {}
        if name != "intact":
            ind = np.diff(W.tocsc().indptr); outd = np.diff(W.indptr)
            print(f"\n{name}: edges {W.nnz:,} (merged duplicates {W0.nnz - W.nnz:,}); out-degree identical: "
                  f"{np.array_equal(outd, outdeg0)}; in-degree max |diff| {np.abs(ind - indeg0).max()}; "
                  f"edges into MN9_L before/after: {W0[:, ro].nnz}/{W[:, ro].nnz}")
        else:
            print(f"\n{name}: edges into MN9_L {W0[:, ro].nnz}")
        for cname, drive in CONDS:
            rs = [fly.poke_channels(drive, seed=s, tag=f"p9_shuffle_{name.replace(' ', '')}_{cname.replace(' ', '')}")
                  for s in SEEDS]
            r = [x.rate for x in rs]
            print(f"  {cname:24s} MN9_L {np.round(r).astype(int)}  mean {np.mean(r):6.1f} Hz", flush=True)
    print(f"\n{(time.perf_counter() - t0) / 60:.1f} min")
