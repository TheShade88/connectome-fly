"""Warm, in-process wrapper around flypoke: the fly as a design judge.

Loads the FlyWire LIF network once, resolves the sensory populations and the
readout neurons once, then answers pokes in ~10 s each. Every real poke is
appended to a JSONL log with its seed so runs are reproducible.

Two entry points:
  poke(sugar_hz, bitter_hz, ...)          the original two-channel call
  poke_channels({name: hz, ...}, ...)     arbitrary named channels:
                                          "sugar", "bitter", "lowsalt", "sugar_0".."sugar_3",
                                          "bitter_0".."bitter_3" (GRNs split by member group)
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flypoke import data as D
from flypoke import sim as S

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # flyfea/brain/fly.py -> repository root
DEFAULT_DATA_DIR = Path(os.environ.get("FLYPOKE_DATA", PROJECT_ROOT / "data"))
DEFAULT_LOG = PROJECT_ROOT / "logs" / "fly_calls.jsonl"

MN9_R = 720575940660219265   # CB0701 right
MN9_L = 720575940618238523   # CB0701 left
N_SPLIT = 4                  # member groups the GRN populations are split into
# Stimulus order matters for reproducibility: Poisson draws are assigned in this order.
# sugar-then-bitter reproduces every log from Phases 1-4.
CHANNEL_ORDER = ["sugar", "bitter", "lowsalt"] + [f"sugar_{k}" for k in range(N_SPLIT)] + [f"bitter_{k}" for k in range(N_SPLIT)]


@dataclass
class PokeResult:
    mn9_r: float
    mn9_l: float
    seed: int
    trials: int
    t_run_ms: float
    wall_s: float
    mn_all: float = float("nan")   # mean rate over all 28 ingestion motor neurons
    readout: str = "right"         # which MN9 is the score; "left" on MaleCNS (its MN9_R is incompletely traced)
    extra: tuple = ()              # rates of the optional extra read-out neurons, in the order given

    @property
    def rate(self) -> float:
        """The score: MN9 firing rate in Hz, right side on FlyWire (matches Shiu et al. figure)."""
        return self.mn9_l if self.readout == "left" else self.mn9_r


def _split_balanced(net: D.Network, idx: np.ndarray, k: int) -> list[np.ndarray]:
    """Split a population into k subsets, round-robin within each (side, cell_type) so every
    subset gets the same mix of left/right and of cell types. Deterministic (sorted by root_id)."""
    df = net.neurons.iloc[idx][["root_id", "side", "cell_type"]].copy()
    df["idx"] = idx
    df = df.sort_values(["side", "cell_type", "root_id"], na_position="last")
    subsets: list[list[int]] = [[] for _ in range(k)]
    for (_, _), grp in df.groupby(["side", "cell_type"], dropna=False, sort=False):
        for n, i in enumerate(grp["idx"].tolist()):
            subsets[n % k].append(int(i))
    return [np.array(sorted(s), dtype=np.int64) for s in subsets]


class FlyJudge:
    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR, log_path: Path | str | None = DEFAULT_LOG,
                 min_syn: int = 5, connectome: str = "flywire", extra_bodies: list | None = None):
        """connectome: "flywire" (FAFB v783, default) or "malecns" (MaleCNS v1.0, docs/malecns.md)."""
        t0 = time.perf_counter()
        self.connectome = connectome
        if connectome == "malecns":
            from . import malecns
            self.net = malecns.build_network(min_syn_eq=min_syn)
            self.mn9 = malecns.mn9_indices(self.net)
            self.readout = "left"
        else:
            self.net = D.build_network(min_syn=min_syn, data_dir=Path(data_dir))
            self.mn9 = self.net.index_of([MN9_R, MN9_L])
            self.readout = "right"
        self.sugar = self.net.select("cell_sub_class=sugar/water")
        self.bitter = self.net.select("cell_sub_class=bitter")
        self.lowsalt = self.net.select("cell_sub_class=low-salt")
        self.mn_all = self.net.select("cell_sub_class=ingestion_motor_neuron")   # empty on MaleCNS
        self.extra = self.net.index_of(extra_bodies) if extra_bodies else np.empty(0, dtype=np.int64)
        self.channels: dict[str, np.ndarray] = {"sugar": self.sugar, "bitter": self.bitter, "lowsalt": self.lowsalt}
        for k, sub in enumerate(_split_balanced(self.net, self.sugar, N_SPLIT)):
            self.channels[f"sugar_{k}"] = sub
        for k, sub in enumerate(_split_balanced(self.net, self.bitter, N_SPLIT)):
            self.channels[f"bitter_{k}"] = sub
        self.log_path = Path(log_path) if log_path else None
        self.load_s = time.perf_counter() - t0
        self._call_id = 0
        self._cache: dict[tuple, PokeResult] = {}   # identical (inputs, seed) -> identical result

    # ------------------------------------------------------------------ core
    def poke_channels(self, drive: dict[str, float], trials: int = 1, t_run_ms: float = 1000.0,
                      seed: int | None = None, tag: str = "") -> PokeResult:
        """Drive named channels at the given Hz (0 or missing = silent); return readouts."""
        if seed is None:
            seed = self._call_id
        self._call_id += 1
        drive = {k: float(drive[k]) for k in CHANNEL_ORDER if drive.get(k) and drive[k] > 0}
        key = (tuple(drive.items()), trials, float(t_run_ms), seed)
        if key in self._cache:
            return self._cache[key]
        stimuli = [S.Stimulus(self.channels[k], hz) for k, hz in drive.items()]
        t0 = time.perf_counter()
        rec = S.run(self.net, stimuli, S.Params(t_run=t_run_ms), n_trials=trials, seed=seed)
        r = rec.rates(self.net.n)
        res = PokeResult(float(r[self.mn9[0]]), float(r[self.mn9[1]]), seed, trials, t_run_ms,
                         time.perf_counter() - t0, float(r[self.mn_all].mean()) if len(self.mn_all) else float("nan"),
                         self.readout, tuple(float(r[k]) for k in self.extra))
        self._log(drive, res, tag)
        self._cache[key] = res
        return res

    def poke(self, sugar_hz: float, bitter_hz: float, trials: int = 1, t_run_ms: float = 1000.0,
             seed: int | None = None, tag: str = "") -> PokeResult:
        """Original two-channel call: drive all sugar and all bitter GRNs."""
        return self.poke_channels({"sugar": sugar_hz, "bitter": bitter_hz}, trials, t_run_ms, seed, tag)

    # ------------------------------------------------------------------ log
    def _log(self, drive: dict[str, float], res: PokeResult, tag: str) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {"t": time.time(), "tag": tag,
               "sugar_hz": drive.get("sugar", 0.0), "bitter_hz": drive.get("bitter", 0.0),
               "drive": drive, "trials": res.trials, "t_run_ms": res.t_run_ms, "seed": res.seed,
               "mn9_r": res.mn9_r, "mn9_l": res.mn9_l, "mn_all": round(res.mn_all, 2),
               "wall_s": round(res.wall_s, 2)}
        if self.connectome != "flywire":
            row["connectome"] = self.connectome
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
