"""MaleCNS v1.0 (Janelia FlyEM, 2026) as a flypoke `Network`, so the same LIF simulator,
`FlyJudge`, mappings and optimisers run on the male fly (see docs/malecns.md).

Data (public, CC BY 4.0), in <FLYPOKE_DATA>/malecns/ (scripts/get_malecns_data.py):
  body-annotations-male-cns-v1.0-minconf-0.5.feather        types, flywireType cross-match, sides
  body-neurotransmitters-male-cns-v1.0.feather               predicted transmitter per body
  connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather   body-to-body synapse counts

Neurons = every body in the traced-only weight graph (brain + optic lobes + nerve cord).
Matching to the FlyWire populations used throughout is by FlyWire cell type
(the MaleCNS `flywireType` column), never by ID:
  sugar/water  flywireType LB3 or LB2d (+ type LB2d with no flywireType)
  bitter       flywireType LB1a,LB1d / LB1b / LB1c / LB1e
  low-salt     flywireType LB2a-b / LB2c / LB4a
  MN9          type MN9 (flywireType CB0701 = the FlyWire MN9 pair used here)
Signs (Shiu et al. rule): acetylcholine, dopamine, serotonin, octopamine +; GABA, glutamate -;
histamine - (absent from FlyWire; histamine-gated chloride channels). Transmitter source per
body: consensus_nt, else predicted_nt, else celltype_predicted_nt, else + (flypoke default).

Synapse-count scale: for 6,355 cell types present in both maps, MaleCNS records a median
1.98x the synapses per neuron of FlyWire (detection difference).
Counts are converted to FlyWire-equivalent counts (raw / SYN_SCALE) and the Shiu rules are then
applied unchanged: keep connections with >= 5 equivalent synapses, w_syn 0.275 mV per synapse.
The readout is MN9_L: MN9_R is labelled "RT Hard to trace" (386 input synapses vs 5,699).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from flypoke.data import Network

from .fly import DEFAULT_DATA_DIR

MCNS_DIR = DEFAULT_DATA_DIR / "malecns"          # fetch with scripts/get_malecns_data.py
ANN = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NT = "body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS = "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather"

NT_SIGN = {"acetylcholine": 1.0, "dopamine": 1.0, "serotonin": 1.0, "octopamine": 1.0,
           "gaba": -1.0, "glutamate": -1.0, "histamine": -1.0}
SUGAR_FW = {"LB3", "LB2d"}
BITTER_FW = {"LB1a,LB1d", "LB1b", "LB1c", "LB1e"}
LOWSALT_FW = {"LB2a-b", "LB2c", "LB4a"}
SYN_SCALE = 1.98   # MaleCNS / FlyWire synapses per neuron, median over matched cell types


def load_neurons(data_dir: Path = MCNS_DIR, body_ids: np.ndarray | None = None) -> pd.DataFrame:
    """One row per body, sorted by bodyId; columns named like flypoke's FlyWire table so
    `Network.select` and `FlyJudge` work unchanged (root_id = bodyId)."""
    a = pd.read_feather(data_dir / ANN)
    if body_ids is not None:
        a = a.set_index("bodyId").reindex(body_ids).rename_axis("bodyId").reset_index()
    fw = a["flywireType"].astype("string")
    sub = pd.Series(pd.NA, index=a.index, dtype="string")
    sub[fw.isin(SUGAR_FW) | (fw.isna() & (a["type"].astype("string") == "LB2d"))] = "sugar/water"
    sub[fw.isin(BITTER_FW)] = "bitter"
    sub[fw.isin(LOWSALT_FW)] = "low-salt"
    side = a["rootSide"].fillna(a["somaSide"]).map({"L": "left", "R": "right"})

    nt = pd.read_feather(data_dir / NT, columns=["body", "consensus_nt", "predicted_nt", "celltype_predicted_nt"])
    nt = nt.set_index("body").reindex(a["bodyId"].to_numpy())
    top = pd.Series(pd.NA, index=nt.index, dtype="string")
    for c in ["celltype_predicted_nt", "predicted_nt", "consensus_nt"]:   # later columns win
        v = nt[c].astype("string")
        top = v.where(v.notna() & (v != "unclear"), top)

    df = pd.DataFrame({
        "root_id": a["bodyId"].to_numpy(np.int64),
        "super_class": a["superclass"].astype("string").to_numpy(),
        "cell_class": a["class"].astype("string").to_numpy(),
        "cell_sub_class": sub.to_numpy(),
        "cell_type": a["type"].astype("string").to_numpy(),
        "flywire_type": fw.to_numpy(),
        "side": side.to_numpy(),
        "top_nt": top.to_numpy(),
        "status": a["statusLabel"].astype("string").to_numpy(),
    })
    return df.sort_values("root_id").reset_index(drop=True)


def build_network(min_syn_eq: float = 5, data_dir: Path = MCNS_DIR, use_cache: bool = True,
                  syn_scale: float = SYN_SCALE) -> Network:
    """Signed N x N matrix of FlyWire-equivalent synapse counts (raw / syn_scale); connections with
    fewer than min_syn_eq equivalent synapses dropped. syn_scale = 1 gives the raw counts."""
    min_raw = min_syn_eq * syn_scale
    cache = data_dir / "cache" / f"W_mineq{min_syn_eq:g}_scale{syn_scale:g}.npz"
    ids_cache = data_dir / "cache" / "body_ids.npy"
    if use_cache and cache.exists() and ids_cache.exists():
        neurons = load_neurons(data_dir, np.load(ids_cache))
        return Network(neurons, sp.load_npz(cache).tocsr(), min_syn_eq)

    w = pd.read_feather(data_dir / WEIGHTS, columns=["body_pre", "body_post", "weight"])
    w = w.groupby(["body_pre", "body_post"], sort=False, as_index=False)["weight"].sum()
    body_ids = np.sort(pd.unique(np.r_[w["body_pre"].to_numpy(), w["body_post"].to_numpy()]))
    neurons = load_neurons(data_dir, body_ids)
    w = w[w["weight"] >= min_raw - 1e-9]
    idx = pd.Index(neurons["root_id"])
    pre = idx.get_indexer(w["body_pre"].to_numpy())
    post = idx.get_indexer(w["body_post"].to_numpy())
    count = (w["weight"].to_numpy() / syn_scale).astype(np.float32)
    sign = neurons["top_nt"].map(NT_SIGN).astype("float64").fillna(1.0).to_numpy(dtype=np.float32)
    W = sp.csr_matrix((count * sign[pre], (pre, post)), shape=(len(neurons), len(neurons)), dtype=np.float32)
    W.sum_duplicates()
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        sp.save_npz(cache, W)
        np.save(ids_cache, body_ids)
    return Network(neurons, W, min_syn_eq)


def mn9_indices(net: Network) -> np.ndarray:
    """[right, left] MN9, same order as fly.MN9_R, fly.MN9_L."""
    nr = net.neurons
    r = np.flatnonzero((nr["cell_type"] == "MN9").to_numpy() & (nr["side"] == "right").to_numpy())
    l = np.flatnonzero((nr["cell_type"] == "MN9").to_numpy() & (nr["side"] == "left").to_numpy())
    assert len(r) == 1 and len(l) == 1, (r, l)
    return np.array([r[0], l[0]])
