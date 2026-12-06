"""Multi-core execution boilerplate for sweeps (N-2 AC, guard sweeps, Monte-Carlo): deterministic, picklable-task, initializer-shared state, serial fallback.

`pmap(fn, items, workers=N)` returns results in the order of `items` regardless of completion order. `backend='process'` (spawn context: identical on Linux and Windows, no
fork-inherited state surprises) for CPU-bound work, `'thread'` for I/O-bound work (HIL/UDP/API calls), `'serial'` for debugging. Large read-only inputs (a network, a case) go
through `initializer`/`initargs` once per worker instead of being pickled with every task. `workers=None` takes `GRIDOS_WORKERS`, else the CPU count. Exceptions in a task are
re-raised in the caller with the task index. `chunk` batches tasks to amortise IPC for many small tasks. `seeds(n, base)` gives independent, reproducible RNG seeds per task.
Not measured here: the build sandbox exposes a single core, so speed-up is untested — only equivalence with the serial result is.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable, Iterable, Sequence

import numpy as np


class TaskError(RuntimeError):
    def __init__(self, index: int, exc: BaseException):
        super().__init__(f"task {index} failed: {type(exc).__name__}: {exc}")
        self.index, self.original = index, exc


def default_workers() -> int:
    env = os.environ.get("GRIDOS_WORKERS")
    if env:
        return max(1, int(env))
    return max(1, os.cpu_count() or 1)


def seeds(n: int, base: int = 0) -> list[int]:
    """n independent reproducible seeds (SeedSequence spawn), the same for the same (n, base) on any machine."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(base).spawn(n)]


def _run_chunk(payload):
    fn, start, items = payload
    out = []
    for k, it in enumerate(items):
        try:
            out.append(fn(it))
        except BaseException as e:                                   # noqa: BLE001 — re-raised with the index in the caller
            return start + k, e, out
    return None, None, out


def pmap(fn: Callable, items: Iterable, workers: int | None = None, backend: str = "process", chunk: int | None = None, initializer: Callable | None = None,
         initargs: Sequence = ()) -> list:
    items = list(items)
    n = len(items)
    workers = default_workers() if workers is None else max(1, int(workers))
    if n == 0:
        return []
    if backend == "serial" or workers == 1 or n == 1:
        if initializer:
            initializer(*initargs)
        res = []
        for i, it in enumerate(items):
            try:
                res.append(fn(it))
            except BaseException as e:                               # noqa: BLE001
                raise TaskError(i, e) from e
        return res
    workers = min(workers, n)
    chunk = chunk or max(1, n // (workers * 4))
    batches = [(fn, s, items[s:s + chunk]) for s in range(0, n, chunk)]
    if backend == "process":
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=initializer, initargs=tuple(initargs))
    elif backend == "thread":
        if initializer:
            initializer(*initargs)
        ex = ThreadPoolExecutor(max_workers=workers)
    else:
        raise ValueError(f"backend must be process | thread | serial, not {backend!r}")
    out: list = [None] * n
    with ex:
        for (fn_, start, its), (bad, exc, part) in zip(batches, ex.map(_run_chunk, batches)):
            if bad is not None:
                raise TaskError(bad, exc) from exc
            out[start:start + len(part)] = part
    return out
