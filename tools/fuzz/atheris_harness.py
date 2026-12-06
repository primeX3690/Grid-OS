"""Coverage-guided fuzzing of the GRID-OS parsers with atheris (libFuzzer).  Also usable by OSS-Fuzz (one target per binary).

    pip install atheris
    python tools/fuzz/atheris_harness.py goose -max_total_time=300 corpus/goose
    python tools/fuzz/atheris_harness.py --list

Seeds from gridos.sim.fuzz_targets are written to the corpus directory first. A crash is any exception outside the target's `allowed` tuple.
"""
import os
import sys
import tempfile

import atheris

with atheris.instrument_imports(include=["gridos"]):
    from gridos.sim import fuzz_targets as T


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] == "--list":
        print("targets:", ", ".join(T.ALL)); return
    name, rest = args[0], args[1:]
    tgt = T.ALL[name]()
    corpus = next((a for a in rest if not a.startswith("-")), None) or tempfile.mkdtemp(prefix=f"gridos-fuzz-{name}-")
    os.makedirs(corpus, exist_ok=True)
    for i, s in enumerate(tgt.seeds):
        with open(os.path.join(corpus, f"seed{i}"), "wb") as f:
            f.write(s)
    flags = [a for a in rest if a.startswith("-")]

    def one(data: bytes) -> None:
        try:
            tgt.fn(data)
        except tgt.allowed:
            pass

    atheris.Setup([sys.argv[0], corpus] + flags, one)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
