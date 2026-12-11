"""Minimal table loader: CSV with the standard library + numpy; Parquet only if pandas+pyarrow are installed (clear error otherwise)."""
from __future__ import annotations

import csv

import numpy as np


def read_table(path: str) -> dict:
    if path.lower().endswith((".parquet", ".pq")):
        try:
            import pandas as pd
            df = pd.read_parquet(path)
        except ImportError as e:
            raise RuntimeError("reading Parquet needs `pip install pandas pyarrow`; or export the data to CSV") from e
        return {c: df[c].to_numpy() for c in df.columns}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: empty table")
    out = {}
    for c in rows[0]:
        col = [r[c] for r in rows]
        try:
            out[c] = np.array([float(x) for x in col])
        except ValueError:
            out[c] = np.array(col, dtype=object)
    return out
