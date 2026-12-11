"""Layer 1 - oil-immersed transformer thermal twin: top-oil and hot-spot temperature, relative ageing, and the load-transfer decision.

Model: the exponential-solution form of the IEC 60076-7 loading guide's differential equations (top-oil, then the two hot-spot terms), integrated by explicit steps:
    k11 * tau_o * d(theta_o)/dt = [(1 + R K^2)/(1 + R)]^x * d_theta_or - (theta_o - theta_a)
    k22 * tau_w * d(d_theta_h1)/dt = k21 * H*g_r * K^y - d_theta_h1
    (tau_o / k22) * d(d_theta_h2)/dt = (k21 - 1) * H*g_r * K^y - d_theta_h2
    theta_h = theta_o + d_theta_h1 - d_theta_h2
Relative ageing rate for non-thermally-upgraded paper:  V = 2^((theta_h - 98)/6)   (V = 1 at 98 C hot-spot).
K = load / rated load. ``Rating`` carries the constants; the defaults are typical ONAN distribution/medium values and MUST be replaced with the test-report values of the real unit
(d_theta_or from the heat-run test, g_r, tau_o, R). Limits (``Limits``) default to the guide's order of magnitude (120 C normal cyclic hot-spot, 130 C long-time emergency, 140 C
short-time emergency); check the transformer class and the guide edition before using them for a real decision. A twin driven only by load and ambient cannot see cooling faults,
oil level, or a sensor error: ``fit_error`` compares the model to a measured top-oil series so a drifting twin is visible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Rating:
    s_rated_mva: float = 40.0
    d_theta_or: float = 55.0       # K, top-oil rise over ambient at rated load
    hg_r: float = 23.0             # K, hot-spot-to-top-oil gradient at rated load (H * g_r)
    R: float = 5.0                 # load loss / no-load loss at rated load
    x: float = 0.8                 # oil exponent (ONAN)
    y: float = 1.3                 # winding exponent (ONAN)
    k11: float = 0.5
    k21: float = 2.0
    k22: float = 2.0
    tau_o_min: float = 210.0
    tau_w_min: float = 10.0


def annex_e_onan_gt1mva() -> Rating:
    """Suggested values from the NON-normative Annex E of IEC 60076-7 for an ONAN transformer above 1 MVA, as published in SP Energy Networks' technical note on calibrating the model
    (x 0.8, y 1.3, R 6, tau_o 210 min, tau_w 10 min, d_theta_hr 26 K, d_theta_or 52 K, k11 0.5, k21 2.0, k22 2.0). Gives 98 C hot-spot at rated load and 20 C ambient. A starting point:
    the heat-run test report of the actual unit replaces it. Other cooling modes (ONAF, OFAF/ODAF) are NOT preset here because no primary source was checked for them."""
    return Rating(s_rated_mva=40.0, d_theta_or=52.0, hg_r=26.0, R=6.0, x=0.8, y=1.3, k11=0.5, k21=2.0, k22=2.0, tau_o_min=210.0, tau_w_min=10.0)


@dataclass
class Limits:
    normal_hs_c: float = 120.0
    long_emergency_hs_c: float = 130.0
    short_emergency_hs_c: float = 140.0
    top_oil_c: float = 105.0
    k_max: float = 1.5             # overload factor ceiling for the class (distribution/medium: check the guide)


@dataclass
class State:
    theta_o: float                 # top-oil temperature, C
    dh1: float = 0.0
    dh2: float = 0.0
    life_lost_h: float = 0.0

    @property
    def hot_spot(self) -> float:
        return self.theta_o + self.dh1 - self.dh2


def steady_state(rt: Rating, K: float, theta_a: float) -> State:
    to = theta_a + ((1 + rt.R * K * K) / (1 + rt.R)) ** rt.x * rt.d_theta_or
    dh1 = rt.k21 * rt.hg_r * K ** rt.y; dh2 = (rt.k21 - 1) * rt.hg_r * K ** rt.y
    return State(to, dh1, dh2)


def ageing_rate(theta_h: float) -> float:
    return 2.0 ** ((theta_h - 98.0) / 6.0)


def step(rt: Rating, st: State, K: float, theta_a: float, dt_min: float) -> State:
    # exact exponential update per equation (stable for any dt, unlike forward Euler when dt ~ tau_w)
    to_ult = theta_a + ((1 + rt.R * K * K) / (1 + rt.R)) ** rt.x * rt.d_theta_or
    a_o = 1 - np.exp(-dt_min / (rt.k11 * rt.tau_o_min)); to = st.theta_o + (to_ult - st.theta_o) * a_o
    h1_ult = rt.k21 * rt.hg_r * K ** rt.y; h2_ult = (rt.k21 - 1) * rt.hg_r * K ** rt.y
    a1 = 1 - np.exp(-dt_min / (rt.k22 * rt.tau_w_min)); a2 = 1 - np.exp(-dt_min * rt.k22 / rt.tau_o_min)
    dh1 = st.dh1 + (h1_ult - st.dh1) * a1; dh2 = st.dh2 + (h2_ult - st.dh2) * a2
    new = State(float(to), float(dh1), float(dh2), st.life_lost_h)
    new.life_lost_h += ageing_rate(new.hot_spot) * dt_min / 60.0
    return new


def simulate(rt: Rating, K: np.ndarray, theta_a: np.ndarray, dt_min: float = 5.0, st0: State | None = None) -> dict:
    st = st0 or steady_state(rt, float(K[0]), float(theta_a[0])); st = State(st.theta_o, st.dh1, st.dh2, 0.0)
    hs = np.empty(len(K)); to = np.empty(len(K)); V = np.empty(len(K))
    for i in range(len(K)):
        st = step(rt, st, float(K[i]), float(theta_a[i]), dt_min)
        hs[i] = st.hot_spot; to[i] = st.theta_o; V[i] = ageing_rate(hs[i])
    return {"hot_spot_c": hs, "top_oil_c": to, "ageing_rate": V, "life_lost_h": st.life_lost_h, "elapsed_h": len(K) * dt_min / 60.0, "final": st}


def max_k_for_hot_spot(rt: Rating, theta_a: float, hs_limit_c: float, hours: float, st0: State | None = None, dt_min: float = 5.0) -> float:
    """Largest constant K that keeps the hot-spot at or below the limit for ``hours`` starting from ``st0`` (bisection)."""
    n = int(hours * 60 / dt_min)
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        r = simulate(rt, np.full(n, mid), np.full(n, theta_a), dt_min, st0)
        (lo, hi) = (mid, hi) if r["hot_spot_c"].max() <= hs_limit_c else (lo, mid)
    return lo


def transfer_plan(units: dict[str, tuple[Rating, State]], load_mw: dict[str, float], theta_a: float, horizon_h: float, limits: Limits | None = None,
                  step_mw: float = 0.5, dt_min: float = 5.0) -> dict:
    """Predicts each unit's peak hot-spot over the horizon at its present load; if any exceeds the normal limit, moves load in ``step_mw`` steps from the hottest to the unit with
    the lowest predicted peak that stays below the limit after the move (min-max greedy). Returns the plan or states that no feasible transfer exists (then: shed load)."""
    lim = limits or Limits()
    load = dict(load_mw); moves = []
    n = int(horizon_h * 60 / dt_min)

    def peak(name: str, mw: float) -> float:
        rt, st = units[name]
        return float(simulate(rt, np.full(n, mw / rt.s_rated_mva), np.full(n, theta_a), dt_min, st)["hot_spot_c"].max())

    for _ in range(400):
        pk = {u: peak(u, load[u]) for u in units}
        hot = max(pk, key=pk.get)
        if pk[hot] <= lim.normal_hs_c:
            return {"feasible": True, "moves": moves, "load_mw": load, "peak_hot_spot_c": pk}
        cands = [u for u in units if u != hot and peak(u, load[u] + step_mw) <= lim.normal_hs_c]
        if not cands:
            return {"feasible": False, "moves": moves, "load_mw": load, "peak_hot_spot_c": pk, "reason": "no unit can take more load inside the hot-spot limit: shed or add cooling"}
        tgt = min(cands, key=lambda u: peak(u, load[u] + step_mw))
        load[hot] -= step_mw; load[tgt] += step_mw; moves.append((hot, tgt, step_mw))
        if load[hot] < 0:
            return {"feasible": False, "moves": moves, "load_mw": load, "peak_hot_spot_c": pk, "reason": "load exhausted"}
    return {"feasible": False, "moves": moves, "load_mw": load, "reason": "iteration limit"}


def fit_error(rt: Rating, K: np.ndarray, theta_a: np.ndarray, measured_top_oil: np.ndarray, dt_min: float = 5.0) -> dict:
    """RMS and max error of the modelled top-oil against measurement: a growing error means a cooling or sensor problem, or wrong constants."""
    sim = simulate(rt, K, theta_a, dt_min, State(float(measured_top_oil[0]), 0, 0))["top_oil_c"]
    e = sim - measured_top_oil
    return {"rms_k": float(np.sqrt(np.mean(e ** 2))), "max_abs_k": float(np.abs(e).max()), "bias_k": float(e.mean())}


# ---------------------------------------------------------------- loaders for the unit's own heat-run report and loading history
REPORT_COLUMNS = ("unit_id", "s_rated_mva", "d_theta_or_k", "hg_r_k", "R", "x", "y", "tau_o_min", "tau_w_min")


def load_reports_csv(path: str) -> dict:
    """Heat-run test reports -> {unit_id: Rating}. Columns: unit_id,s_rated_mva,d_theta_or_k,hg_r_k,R,x,y,tau_o_min,tau_w_min[,k11,k21,k22] (extra columns such as report_ref, test_date are kept out of the model).
    A row with a missing/non-numeric/non-physical value is rejected with its line number; nothing is imputed (a guessed oil exponent would look like a result)."""
    import csv
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        miss = [c for c in REPORT_COLUMNS if c not in (rd.fieldnames or [])]
        if miss:
            raise ValueError(f"{path}: missing columns {miss}")
        for i, r in enumerate(rd, start=2):
            try:
                v = {c: float(r[c]) for c in REPORT_COLUMNS[1:]}
                extra = {k: float(r[k]) for k in ("k11", "k21", "k22") if r.get(k) not in (None, "")}
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path} line {i}: {e}")
            if not (v["s_rated_mva"] > 0 and v["d_theta_or_k"] > 0 and v["hg_r_k"] > 0 and v["R"] > 0 and 0.3 <= v["x"] <= 1.2 and 1.0 <= v["y"] <= 2.2 and v["tau_o_min"] > 0 and v["tau_w_min"] > 0):
                raise ValueError(f"{path} line {i}: constants outside physical range")
            uid = r["unit_id"].strip()
            if not uid or uid in out:
                raise ValueError(f"{path} line {i}: empty or duplicate unit_id {uid!r}")
            out[uid] = Rating(v["s_rated_mva"], v["d_theta_or_k"], v["hg_r_k"], v["R"], v["x"], v["y"], tau_o_min=v["tau_o_min"], tau_w_min=v["tau_w_min"], **extra)
    if not out:
        raise ValueError(f"{path}: no units")
    return out


def load_loading_csv(path: str) -> dict:
    """Loading history -> {unit_id: dict(K, ambient_c, top_oil_c or None, dt_min)}. Columns: unit_id,ts_min,load_pu,ambient_c[,top_oil_c]; rows per unit must be evenly spaced in ts_min."""
    import csv
    rows: dict = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for i, r in enumerate(csv.DictReader(fh), start=2):
            try:
                rows.setdefault(r["unit_id"], []).append((float(r["ts_min"]), float(r["load_pu"]), float(r["ambient_c"]), float(r["top_oil_c"]) if r.get("top_oil_c") not in (None, "") else float("nan")))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path} line {i}: {e}")
    out = {}
    for u, rs in rows.items():
        a = np.array(sorted(rs)); dts = np.diff(a[:, 0])
        if len(a) < 3 or not np.allclose(dts, dts[0]):
            raise ValueError(f"{path}: unit {u} needs >= 3 evenly spaced rows")
        out[u] = {"K": a[:, 1], "ambient_c": a[:, 2], "top_oil_c": None if np.isnan(a[:, 3]).all() else a[:, 3], "dt_min": float(dts[0])}
    return out


# ---------------------------------------------------------------- MENA pack: 50-55 C+ ambient derating (IEEE C57.91 hot-spot basis)
def max_load_at_ambient(ambient_c: float, hot_spot_limit_c: float = 120.0, solar_uplift_k: float = 0.0, params=None) -> float:
    """Largest steady per-unit load that keeps the winding hot spot <= limit at ``ambient_c`` (+ optional solar-gain uplift of the oil for outdoor units). At 55 C an
    ONAN unit with typical 55 K top-oil / 25 K gradient is limited to ~0.86 pu for 120 C hot spot: the nameplate rating assumes a 30 C average ambient."""
    from .transformer_c5791 import C5791, max_loading
    return max_loading(params or C5791(), ambient_c + solar_uplift_k, hot_spot_limit_c)


def derating_table(ambients=(30, 40, 45, 50, 55, 60)) -> dict:
    return {a: max_load_at_ambient(float(a)) for a in ambients}
