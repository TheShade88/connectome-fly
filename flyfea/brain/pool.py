"""A pool of FlyJudge workers. The LIF loop is single-threaded numpy, the weight
matrix is ~30 MB, and this machine has 12 logical CPUs, so N processes give ~N x throughput.

    with FlyPool(n_workers=6) as pool:
        results = pool.map([({"sugar": 100, "bitter": 0}, seed, tag), ...])   # -> list[PokeResult]

Each worker loads its own FlyJudge (1 s) and logs to logs/fly_calls_w<k>.jsonl.
The parent keeps an exact-input cache so repeated (drive, seed) jobs are never dispatched.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path

from .fly import DEFAULT_LOG, PokeResult

_worker_fly = None


def _init(worker_id: int, log_dir: str, connectome: str = "flywire", extra_bodies=None) -> None:
    global _worker_fly
    from .fly import FlyJudge
    name = f"fly_calls_w{worker_id}.jsonl" if connectome == "flywire" else f"fly_calls_{connectome}_w{worker_id}.jsonl"
    _worker_fly = FlyJudge(log_path=Path(log_dir) / name, connectome=connectome, extra_bodies=extra_bodies)


def _run(job):
    drive, seed, tag = job
    r = _worker_fly.poke_channels(drive, seed=seed, tag=tag)
    return r


class FlyPool:
    def __init__(self, n_workers: int = 6, log_dir: Path | str | None = None, connectome: str = "flywire",
                 extra_bodies: list | None = None):
        """connectome "malecns": workers load MaleCNS and log to fly_calls_malecns_w<k>.jsonl."""
        self.n_workers = n_workers
        self.connectome = connectome
        self.extra_bodies = extra_bodies        # extra read-out neurons (e.g. MN9 premotor inputs) recorded on every poke
        self.log_dir = str(log_dir or DEFAULT_LOG.parent)
        self._pool: mp.pool.Pool | None = None
        self._cache: dict[tuple, PokeResult] = {}
        self.n_real = 0

    def __enter__(self):
        # one BLAS thread per worker: spawned children inherit the environment, and the
        # LIF loop is memory-bound, so extra BLAS threads only contend
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(v, "1")
        ctx = mp.get_context("spawn")
        # each worker gets a distinct id via a shared counter is overkill; use a queue of ids
        ids = ctx.Manager().Queue()
        for k in range(self.n_workers):
            ids.put(k)
        self._pool = ctx.Pool(self.n_workers, initializer=_init_from_queue, initargs=(ids, self.log_dir, self.connectome, self.extra_bodies))
        return self

    def __exit__(self, *exc):
        self._pool.close(); self._pool.join()

    @staticmethod
    def _key(drive: dict[str, float], seed: int) -> tuple:
        return (tuple(sorted((k, float(v)) for k, v in drive.items() if v and v > 0)), seed)

    def map(self, jobs: list[tuple[dict[str, float], int, str]]) -> list[PokeResult]:
        """Evaluate jobs in parallel, deduplicating against the cache and within the batch."""
        out: list[PokeResult | None] = [None] * len(jobs)
        todo: dict[tuple, list[int]] = {}
        for i, (drive, seed, tag) in enumerate(jobs):
            k = self._key(drive, seed)
            if k in self._cache:
                out[i] = self._cache[k]
            else:
                todo.setdefault(k, []).append(i)
        if todo:
            unique_jobs = [jobs[idxs[0]] for idxs in todo.values()]
            results = self._pool.map(_run, unique_jobs, chunksize=1)
            self.n_real += len(unique_jobs)
            for (k, idxs), r in zip(todo.items(), results):
                self._cache[k] = r
                for i in idxs:
                    out[i] = r
        return out  # type: ignore[return-value]


def _init_from_queue(ids, log_dir, connectome="flywire", extra_bodies=None):
    _init(ids.get(), log_dir, connectome, extra_bodies)
