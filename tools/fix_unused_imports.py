#!/usr/bin/env python
"""Remove unused imports from src/gridos, conservatively.

A name is removed only if (a) nothing in its own module uses it (see dead_code_audit.unused_imports) AND (b) no other file imports that name from this module or mentions
"<module>.<name>" (re-exports and monkeypatch strings are kept). Each edited file must still compile; otherwise it is restored. Dry run by default: pass --apply to write.
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dead_code_audit as A  # noqa: E402

ROOT = A.ROOT


def modname(p: pathlib.Path) -> str:
    parts = list(p.relative_to(ROOT / "src").with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args(argv)
    src = list(A._files("src/gridos")); corpus_files = src + list(A._files("tests")) + list(A._files("tools")) + list(A._files("examples"))
    imported_from: set = set(); text = ""
    for p in corpus_files:
        t = p.read_text(encoding="utf-8", errors="ignore"); text += "\n" + t
        for n in ast.walk(ast.parse(t)):
            if isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    pkg = modname(p).split(".")
                    pkg = pkg if p.name == "__init__.py" else pkg[:-1]
                    base = ".".join(pkg[: len(pkg) - (n.level - 1)] + ([n.module] if n.module else []))
                for al in n.names:
                    imported_from.add((base, al.name))
    removed = 0; files = 0
    for p in src:
        un = A.unused_imports(p)
        if not un:
            continue
        mod = modname(p)
        drop = {name for ln, name in un if (mod, name) not in imported_from and f"{mod}.{name}" not in text}
        if not drop:
            continue
        orig = p.read_text(encoding="utf-8"); lines = orig.splitlines(keepends=True); tree = ast.parse(orig)
        edits = []
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"):
                keep = [al for al in n.names if (al.asname or al.name).split(".")[0] not in drop]
                if len(keep) == len(n.names):
                    continue
                indent = re.match(r"\s*", lines[n.lineno - 1]).group(0)
                if not keep:
                    new = ""
                elif isinstance(n, ast.Import):
                    new = indent + "import " + ", ".join(al.name + (f" as {al.asname}" if al.asname else "") for al in keep) + "\n"
                else:
                    new = indent + "from " + "." * n.level + (n.module or "") + " import " + ", ".join(al.name + (f" as {al.asname}" if al.asname else "") for al in keep) + "\n"
                edits.append((n.lineno, n.end_lineno, new))
        new_lines = list(lines)
        for s, e, new in sorted(edits, reverse=True):
            new_lines[s - 1:e] = [new] if new else []
        out = "".join(new_lines)
        try:
            compile(out, str(p), "exec")
            t2 = ast.parse(out)
            for n in ast.walk(t2):                                              # an emptied block (try/if body) would not compile: caught above
                pass
        except SyntaxError:
            print("skip (would not compile):", p.relative_to(ROOT)); continue
        removed += len(edits); files += 1
        print(("fix " if a.apply else "would fix ") + f"{p.relative_to(ROOT)}: {sorted(drop)}")
        if a.apply:
            p.write_text(out, encoding="utf-8")
    print(f"{removed} import statements in {files} files {'edited' if a.apply else 'would be edited'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
