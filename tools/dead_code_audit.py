#!/usr/bin/env python
"""Dead-code and duplicate audit (static, AST based, no third-party tools).

Reports, for src/gridos:
  1. UNUSED IMPORTS      a name imported in a module and never used there (``__init__`` re-exports and ``# noqa`` lines are skipped)
  2. UNREFERENCED DEFS   a function/class/method whose name appears nowhere else in src, tests, tools or docs (as an identifier, attribute or inside a string). Public API that is meant
                         for the user to call (loaders, CLI entry points) shows up here too: that is why the output is a REVIEW list, not an auto-delete list.
  3. DUPLICATE BODIES    two or more functions whose normalised AST (names of locals and constants ignored, docstring ignored) is identical and has >= 6 statements

    python tools/dead_code_audit.py [--json outputs/dead_code.json] [--strict]    # --strict: exit 1 when unused imports or exact duplicates exist
A name is treated as referenced if it appears ANYWHERE as text outside its own definition line (dynamic dispatch such as globals()["_" + name] is why a text search is used).
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _files(*dirs, exts=(".py",)):
    for d in dirs:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p.suffix in exts and "__pycache__" not in p.parts and "node_modules" not in p.parts:
                yield p


def unused_imports(path: pathlib.Path) -> list:
    src = path.read_text(encoding="utf-8"); tree = ast.parse(src); lines = src.splitlines()
    if path.name == "__init__.py":
        return []
    imported: dict = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imported[(a.asname or a.name).split(".")[0]] = n.lineno
        elif isinstance(n, ast.ImportFrom) and n.module != "__future__":
            for a in n.names:
                imported[a.asname or a.name] = n.lineno
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    strs = " ".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))     # names in __all__, annotations in strings
    out = []
    for name, ln in imported.items():
        if name in used or name == "*" or re.search(rf"\b{re.escape(name)}\b", strs) or "noqa" in lines[ln - 1]:
            continue
        out.append((ln, name))
    return sorted(out)


class _Norm(ast.NodeTransformer):
    def visit_Name(self, n):
        return ast.copy_location(ast.Name(id="_", ctx=n.ctx), n)

    def visit_arg(self, n):
        return ast.copy_location(ast.arg(arg="_", annotation=None), n)

    def visit_Constant(self, n):
        return ast.copy_location(ast.Constant(value=type(n.value).__name__), n)

    def visit_Attribute(self, n):
        self.generic_visit(n)
        return n


def duplicates(files, min_stmts: int = 6) -> list:
    groups = collections.defaultdict(list)
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = n.body[1:] if (n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant)) else n.body
                if sum(1 for _ in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(_, ast.stmt)) < min_stmts:
                    continue
                m = _Norm().visit(ast.Module(body=[ast.fix_missing_locations(b) for b in body], type_ignores=[]))
                groups[hashlib.sha1(ast.dump(m).encode()).hexdigest()].append(f"{p.relative_to(ROOT)}:{n.lineno} {n.name}")
    return [g for g in groups.values() if len(g) > 1]


def unreferenced(files, corpus_files) -> list:
    corpus = {p: p.read_text(encoding="utf-8", errors="ignore") for p in corpus_files}
    all_text = "\n".join(corpus.values())
    counts = collections.Counter(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", all_text))
    try:                                                                       # scenario functions are looked up as globals()["_" + name.replace("-", "_")]
        sys.path.insert(0, str(ROOT / "src")); from gridos.sim import cli
        for n in cli.SCENARIOS + cli.V07 + cli.V08 + cli.V09 + cli.V10 + cli.V11 + cli.V12 + cli.V13 + cli.V14:
            counts["_" + n.replace("-", "_")] += 2; counts[n.replace("-", "_")] += 2
    except Exception:
        pass
    out = []
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = n.name
                if name.startswith("__") or name.startswith("test_"):
                    continue
                if counts[name] <= 1:                                              # only its own definition mentions it
                    deco = [ast.unparse(d) for d in getattr(n, "decorator_list", [])]
                    if any(("app." in d or "router." in d or "property" in d or "setter" in d or "fixture" in d or "validator" in d) for d in deco):
                        continue
                    out.append(f"{p.relative_to(ROOT)}:{n.lineno} {'class' if isinstance(n, ast.ClassDef) else 'def'} {name}")
    return sorted(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default=str(ROOT / "outputs" / "dead_code.json")); ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    src = list(_files("src/gridos"))
    ui = [p for p in _files("ui/src", exts=(".ts", ".tsx"))]
    corpus = src + list(_files("tests")) + list(_files("tools")) + list(_files("docs", exts=(".md",))) + [ROOT / "README.md"] + list(_files("scenarios", exts=(".json", ".yaml", ".toml", ".md", ".py"))) + ui
    ui_imports = {str(p.relative_to(ROOT)): unused_imports(p) for p in src}
    ui_imports = {k: v for k, v in ui_imports.items() if v}
    dup = duplicates(src)
    unref = unreferenced(src, corpus)
    res = {"unused_imports": {k: [f"{ln}:{n}" for ln, n in v] for k, v in ui_imports.items()}, "duplicate_bodies": dup, "unreferenced_defs": unref}
    pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.json).write_text(json.dumps(res, indent=1))
    n_imp = sum(len(v) for v in ui_imports.values())
    print(f"unused imports: {n_imp} in {len(ui_imports)} files | duplicate function bodies: {len(dup)} groups | defs referenced nowhere else: {len(unref)}")
    for g in dup[:15]:
        print("  duplicate:", " == ".join(g))
    return 1 if (a.strict and (n_imp or dup)) else 0


if __name__ == "__main__":
    sys.exit(main())
