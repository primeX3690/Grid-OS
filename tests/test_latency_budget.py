from gridos.sim import latency_budget as L


def test_goose_chain_reports_every_stage_and_the_software_side_fits_the_3ms_class_at_the_median():
    r = L.goose_trip_chain(200)
    assert set(r) >= {"decide", "encode", "transport", "decode", "apply", "total", "budget_ms", "meets_budget_p99", "transport_used"}
    assert r["total"]["p50_ms"] < 3.0 and r["total"]["p99_ms"] >= r["total"]["p50_ms"] and r["total"]["n"] == 200
    stage_sum = sum(r[k]["p50_ms"] for k in ("decide", "encode", "transport", "decode", "apply"))
    assert stage_sum <= r["total"]["p50_ms"] * 1.5 + 0.05                             # the stages account for the total


def test_other_chains_are_measured_and_labelled_with_their_budget():
    m = L.mms_read_chain(60)
    if m is not None:
        assert m["read"]["p50_ms"] < m["budget_ms"] and "TT3" in m["budget_name"]
    s = L.sep2_control_chain(20)
    assert s["poll_and_map"]["p50_ms"] < 1000 and s["meets_budget_p99"]
    d = L.dlms_poll_chain(60)
    assert d["hls5_association_ms"] > 0 and d["get"]["p50_ms"] < 50


def test_run_all_carries_the_caveat():
    r = L.run_all(60)
    assert "excludes NIC" in r["caveat"] and r["goose_trip"]["budget_name"].startswith("IEC 61850-5 TT6")
