"""Small mutation fuzzer for the protocol parsers and state machines (dependency-free, deterministic from a seed).

Strategy: start from valid seed inputs, apply 1-4 random mutations (bit flip, byte set, 'interesting' value, insert, delete, truncate, duplicate chunk,
splice another seed), optionally run a target-specific `fixup` (recompute a CRC / length so the mutant gets past the integrity check and reaches the
parser behind it), call the target. A target passes if it returns or raises only an exception in its `allowed` tuple; anything else (or a hang over
`timeout_s` per call) is recorded as a finding with the exact input. This is black-box fuzzing: coverage-guided fuzzing of the same targets is
provided in tools/fuzz/atheris_harness.py (atheris / OSS-Fuzz).
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable

INTERESTING = [0x00, 0x01, 0x7F, 0x80, 0x81, 0x82, 0x83, 0xFE, 0xFF]


@dataclass
class Target:
    name: str
    fn: Callable[[bytes], object]
    seeds: list
    allowed: tuple = ()
    fixup: Callable[[bytes], bytes] | None = None
    max_len: int = 4096


@dataclass
class Report:
    target: str
    iterations: int
    findings: list = field(default_factory=list)       # (exception repr, input hex)
    seconds: float = 0.0
    distinct_outcomes: int = 0


def mutate(data: bytes, rng: random.Random, seeds: list, max_len: int) -> bytes:
    b = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        op = rng.randrange(8)
        if op == 0 and b:
            i = rng.randrange(len(b)); b[i] ^= 1 << rng.randrange(8)
        elif op == 1 and b:
            b[rng.randrange(len(b))] = rng.randrange(256)
        elif op == 2 and b:
            b[rng.randrange(len(b))] = rng.choice(INTERESTING)
        elif op == 3:
            b[rng.randrange(len(b) + 1):0] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        elif op == 4 and len(b) > 1:
            i = rng.randrange(len(b)); del b[i:i + rng.randint(1, 8)]
        elif op == 5 and len(b) > 1:
            del b[rng.randrange(len(b)):]
        elif op == 6 and b:
            i = rng.randrange(len(b)); j = min(len(b), i + rng.randint(1, 16)); b[i:i] = b[i:j]
        elif op == 7:
            o = rng.choice(seeds); i = rng.randrange(len(b) + 1); b[i:] = o[rng.randrange(len(o) + 1):]
    return bytes(b[:max_len])


def run(target: Target, iterations: int = 20000, seed: int = 0, timeout_s: float = 2.0, time_budget_s: float | None = None) -> Report:
    rng = random.Random(seed)
    rep = Report(target.name, 0)
    t0 = time.perf_counter()
    outcomes: set = set()
    corpus = list(target.seeds)
    for i in range(iterations):
        if time_budget_s is not None and time.perf_counter() - t0 > time_budget_s:
            break
        data = mutate(rng.choice(corpus), rng, target.seeds, target.max_len)
        if target.fixup is not None and rng.random() < 0.6:
            try:
                data = target.fixup(data)
            except Exception:
                pass
        t1 = time.perf_counter()
        try:
            out = target.fn(data)
            outcomes.add(("ok", repr(out)[:40]))
        except target.allowed as e:
            outcomes.add((type(e).__name__, str(e)[:30]))
        except Exception as e:                       # noqa: BLE001 - this is exactly what we are looking for
            rep.findings.append((f"{type(e).__name__}: {e}"[:200], data.hex()))
            if len(rep.findings) >= 20:
                rep.iterations = i + 1
                break
        if time.perf_counter() - t1 > timeout_s:
            rep.findings.append((f"slow input ({time.perf_counter() - t1:.1f}s)", data.hex()))
        if len(outcomes) < 5000 and rng.random() < 0.02:
            corpus.append(data)                      # keep a few mutants as new seeds (cheap corpus growth)
        rep.iterations = i + 1
    rep.seconds = time.perf_counter() - t0
    rep.distinct_outcomes = len(outcomes)
    return rep
