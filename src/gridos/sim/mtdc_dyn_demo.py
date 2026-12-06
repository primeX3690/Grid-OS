"""MTDC DC-capacitor dynamics: load rejection, slack loss, cable trip, capacitor-size sweep."""
from __future__ import annotations

from gridos.l1_twin.hvdc_mtdc_dyn import DCDyn, MTDCDynamics
from gridos.l1_twin.hvdc_multi import DCCable, DCTerminal, MTDCNetwork


def droop_mesh() -> MTDCNetwork:
    T = {"A": DCTerminal("A", "A1", rating_mw=500, mode="DROOP", droop_mw_per_pu=1000, p_order_mw=250),
         "B": DCTerminal("B", "A2", rating_mw=500, mode="DROOP", droop_mw_per_pu=3000, p_order_mw=250),
         "C": DCTerminal("C", "A3", rating_mw=500, mode="P", p_order_mw=-500),
         "D": DCTerminal("D", "A4", rating_mw=300, mode="P", p_order_mw=0)}
    cab = [DCCable("A", "B", 0.01), DCCable("B", "C", 0.01), DCCable("A", "C", 0.012), DCCable("C", "D", 0.01), DCCable("B", "D", 0.02)]
    return MTDCNetwork(T, cab)


def radial_slack() -> MTDCNetwork:
    T = {"A": DCTerminal("A", "A1", rating_mw=600, mode="VDC"), "B": DCTerminal("B", "A2", rating_mw=400, mode="P", p_order_mw=-200),
         "C": DCTerminal("C", "A3", rating_mw=400, mode="P", p_order_mw=-100)}
    return MTDCNetwork(T, [DCCable("A", "B", 0.01), DCCable("A", "C", 0.015)])


def dc_cases(hc_values=(0.01, 0.04, 0.12)) -> dict:
    out = {"load_rejection": {}}
    for hc in hc_values:                                              # sink drops 500 -> 300 MW at t = 0.2 s
        m = MTDCDynamics(droop_mesh(), DCDyn(hc_s=hc))
        m.run(0.2); m.set_order("C", -300); m.run(2.0)
        q = m.quasi_steady()
        r = m.result()
        out["load_rejection"][f"hc={hc:g}s"] = {"v_peak_pu": round(max(r["v_max"].values()), 4), "settle_s": m.settle_time(0.2),
                                                 "max_dev_from_quasi_steady_pu": round(max(abs(m.v[n] - q["v"][n]) for n in m.v), 6)}
    m = MTDCDynamics(radial_slack()); m.run(0.2); m.trip_terminal("A"); m.run(1.0)
    out["slack_loss_radial"] = {"blocked": sorted(m.blocked), "events": [(float(e[0]), e[1]) for e in m.log], "v_min_pu": round(min(m.result()["v_min"].values()), 3)}
    m = MTDCDynamics(droop_mesh()); m.run(0.2); m.trip_cable("A", "C"); m.run(1.5)
    q = m.quasi_steady()
    out["cable_trip_mesh"] = {"blocked": sorted(m.blocked), "max_dev_from_quasi_steady_pu": round(max(abs(m.v[n] - q["v"][n]) for n in m.v), 6),
                              "v_peak_pu": round(max(m.result()["v_max"].values()), 4)}
    return out
