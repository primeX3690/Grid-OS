from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

from .profile import CountryProfile
from .tables import read_table


def _calendar(ts_h: np.ndarray, holidays: set) -> np.ndarray:
    hod = ts_h % 24
    dow = (ts_h // 24 + 4) % 7                               # epoch day 0 was a Thursday
    day = (ts_h // 24).astype(int)
    hol = np.array([1.0 if int(d) in holidays else 0.0 for d in day])
    return np.column_stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24), dow, (dow >= 5).astype(float), hol])


def _iso_day(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() // 86400)


def train_load(t: dict, holidays: set, out_dir: str, min_rows: int = 24 * 21) -> dict:
    ts, y = np.asarray(t["ts_h"], float), np.asarray(t["load_mw"], float)
    if len(y) < min_rows:
        raise ValueError(f"need >= {min_rows} hourly rows to train a load model, got {len(y)}")
    temp = np.asarray(t["temp_c"], float) if "temp_c" in t else np.zeros_like(y)
    lag24, lag168 = np.roll(y, 24), np.roll(y, 168)
    X = np.column_stack([_calendar(ts, holidays), temp, lag24, lag168])
    ok = np.arange(len(y)) >= 168
    X, y, ts = X[ok], y[ok], ts[ok]
    cut = int(0.8 * len(y))                                  # time-ordered split: never train on the future
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=1).fit(X[:cut], y[:cut])
    pred = m.predict(X[cut:])
    naive = X[cut:, -2]                                      # seasonal naive: same hour yesterday
    mape = lambda a, b: float(np.mean(np.abs(a - b) / np.maximum(np.abs(a), 1e-6)) * 100)
    met = {"rows": int(len(y)), "mape_pct": mape(y[cut:], pred), "naive_mape_pct": mape(y[cut:], naive)}
    met["beats_naive"] = met["mape_pct"] < met["naive_mape_pct"]
    path = os.path.join(out_dir, "load_model.joblib")
    import joblib
    joblib.dump({"model": m, "features": ["sin_h", "cos_h", "dow", "weekend", "holiday", "temp_c", "lag24", "lag168"]}, path)
    met["file"], met["sha256"] = path, hashlib.sha256(open(path, "rb").read()).hexdigest()
    return met


def train_theft(t: dict, out_dir: str) -> dict:
    ids = np.asarray(t["meter_id"]).astype(str); kwh = np.asarray(t["kwh"], float)
    uniq = sorted(set(ids))
    feats = []
    for u in uniq:
        v = kwh[ids == u]
        if len(v) < 48:
            raise ValueError(f"meter {u}: need >= 48 readings")
        h = len(v) // 2
        feats.append([v.mean(), v.std() / (v.mean() + 1e-9), np.mean(v < 0.05 * (np.median(kwh) + 1e-9)), (v[:h].mean() - v[h:].mean()) / (v[:h].mean() + 1e-9)])
    F = np.array(feats)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=1).fit(F)
    score = -iso.score_samples(F)
    order = np.argsort(-score)
    import joblib
    path = os.path.join(out_dir, "theft_model.joblib")
    joblib.dump({"model": iso, "features": ["mean", "cv", "near_zero_frac", "step_drop"], "meters": uniq}, path)
    return {"meters": len(uniq), "top_suspects": [{"meter": uniq[i], "score": float(score[i])} for i in order[:10]], "file": path,
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}


def run(p: CountryProfile) -> dict:
    """Fine-tune the layer-4/5 load model (calendar + holidays + weather + lags) and the meter-anomaly (theft) model on local history. Reports hold-out MAPE against a
    seasonal-naive baseline; a model that does not beat the baseline is flagged and should not be deployed."""
    rep = {"step": "train-local-ai", "errors": [], "warnings": []}
    d = p.get("data") or {}
    out = p.out_dir
    hol = {_iso_day(x) for x in d.get("holidays", [])}
    try:
        if d.get("load_csv"):
            rep["load"] = train_load(read_table(p.path(d["load_csv"])), hol, out)
            if not rep["load"]["beats_naive"]:
                rep["warnings"].append("load model does not beat the seasonal-naive baseline on the hold-out: more data or features needed")
        else:
            rep["warnings"].append("no data.load_csv: load model skipped")
        if d.get("meters_csv"):
            rep["theft"] = train_theft(read_table(p.path(d["meters_csv"])), out)
        else:
            rep["warnings"].append("no data.meters_csv: theft model skipped")
    except (KeyError, ValueError, RuntimeError, OSError) as e:
        rep["errors"].append(str(e))
    rep["ok"] = not rep["errors"] and ("load" in rep or "theft" in rep)
    with open(os.path.join(out, "models_manifest.json"), "w") as f:
        json.dump({k: v for k, v in rep.items() if k in ("load", "theft")}, f, indent=2)
    return rep
