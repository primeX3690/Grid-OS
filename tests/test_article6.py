import pytest
from gridos.l3_packets.article6 import Article6Error, Authorization, ITMOLedger, PacketReceipt, reconcile_with_tool_csv


def ledger(cap=10_000.0):
    L = ITMOLedger()
    L.authorize(Authorization("NP-HYDRO-001", "NP", 2026, 2028, cap, acquirers=("IN", "BD")))
    for i in range(4):
        L.receipt(f"p{i}", "NP", "IN", 5000.0, f"2026-11-0{i + 1}T18:00Z/PT15M", "NP-HYDRO-001")           # 5000 MWh x 0.71 = 3550 t each
    return L


def test_issuance_follows_delivered_energy_and_displaced_factor():
    L = ledger()
    b = L.issue("NP-HYDRO-001", ["p0", "p1"], 2026)
    assert b.qty == int(2 * 5000 * 0.71) and (b.serial_from, b.serial_to) == (1, 7100) and b.holder == "NP"
    with pytest.raises(Article6Error, match="already used"):
        L.issue("NP-HYDRO-001", ["p1"], 2026)                                                         # a packet cannot back two issuances
    L2 = ITMOLedger(); L2.authorize(Authorization("X", "NP", 2026, 2026, 1e6))
    L2.receipt("a", "NP", "NP2", 100.0, "t", "X")
    with pytest.raises(Article6Error, match="nothing to issue"):
        L2.issue("X", ["a"], 2026)                                                                    # sink factor 0 (unknown country): nothing displaced


def test_authorisation_cap_vintage_and_acquirer_are_enforced():
    L = ledger(cap=5000.0)
    with pytest.raises(Article6Error, match="cap"):
        L.issue("NP-HYDRO-001", ["p0", "p1"], 2026)
    with pytest.raises(Article6Error, match="vintage"):
        L.issue("NP-HYDRO-001", ["p0"], 2031)
    with pytest.raises(Article6Error, match="not authorised"):
        ITMOLedger().issue("none", [], 2026)
    b = L.issue("NP-HYDRO-001", ["p0"], 2026)
    with pytest.raises(Article6Error, match="not an authorised acquirer"):
        L.first_transfer(b, "DE")


def test_corresponding_adjustment_is_conserved_and_units_are_used_once():
    L = ledger()
    b = L.issue("NP-HYDRO-001", ["p0", "p1"], 2026)
    part = L.first_transfer(b, "IN", 4000, year=2026)
    assert part.qty == 4000 and L.emissions_balance("NP") == 4000 and L.emissions_balance("IN") == 0
    L.transfer(part, "BD")
    L.use_ndc(part, year=2030)
    assert L.emissions_balance("BD") == -4000 and L.emissions_balance("NP") == 4000
    chk = L.ca_balance_check()
    assert chk["consistent"] and chk["ca_add"] == 4000 and chk["ca_sub"] == 4000 and chk["outstanding"] == 0
    with pytest.raises(Article6Error, match="already used"):
        L.use_ndc(part)
    with pytest.raises(Article6Error):
        L.first_transfer(part, "IN")
    rest = [x for x in L.blocks if x.state == "issued"][0]
    with pytest.raises(Article6Error, match="never first-transferred"):
        L.use_ndc(rest)                                                                             # cannot count a unit that the host has not adjusted for
    L.first_transfer(rest, "IN")
    assert L.ca_balance_check()["outstanding"] == rest.qty                                          # adjusted by the host, not yet claimed by anyone


def test_chain_detects_tampering_and_duplicate_packets():
    L = ledger()
    assert L.chain_ok()
    with pytest.raises(Article6Error, match="duplicate"):
        L.receipt("p0", "NP", "IN", 1.0, "t", "NP-HYDRO-001")
    r, spent = L.receipts["p1"]
    L.receipts["p1"] = (PacketReceipt(r.packet_id, r.src, r.dst, r.mwh * 2, r.interval, r.activity, r.prev_hash, r.hash), spent)
    assert not L.chain_ok()
    with pytest.raises(Article6Error):
        L.receipt("q", "NP", "NP", 1.0, "t", "a")


def test_btr_structured_summary_rows_add_up():
    L = ledger(cap=1e6)
    b = L.issue("NP-HYDRO-001", ["p0", "p1", "p2"], 2026)
    first = L.first_transfer(b, "IN", 6000, year=2026)
    L.use_ndc(first, 2030)
    other = [x for x in L.blocks if x.state == "issued"][0]
    L.cancel(other)
    (row,) = L.btr_structured_summary(2026)
    assert row["issued"] == 10650
    assert row["first_transferred"] == 6000 and row["used"] == 6000 and row["cancelled"] == row["issued"] - 6000 and row["corresponding_adjustment_applied"] == 6000
    assert row["held_by_host"] == 0 and row["first_transfers_by_acquirer"] == {"IN": 6000}


def test_reconciliation_with_the_standards_tool_export(tmp_path):
    L = ledger()
    b = L.issue("NP-HYDRO-001", ["p0"], 2026)
    L.first_transfer(b, "IN", year=2026)
    f = tmp_path / "tool.csv"
    f.write_text(f"country,vintage,ca_tco2e\nNP,2026,{b.qty}\n")
    assert reconcile_with_tool_csv(L, str(f))["matched"]
    f.write_text(f"country,vintage,ca_tco2e\nNP,2026,{b.qty - 10}\nBT,2026,500\n")
    r = reconcile_with_tool_csv(L, str(f))
    assert not r["matched"] and {(d["country"], d["delta"]) for d in r["differences"]} == {("NP", 10.0), ("BT", -500.0)}


# ---- 0.71 kg/kWh baseline, renewable 0.00, reconciliation export ------------------------------------------------------------------------------------------
def test_baseline_emission_factors_are_the_specified_ones():
    from gridos.l3_packets import article6 as A
    assert A.BASELINE_GRID_EF_KG_PER_KWH == 0.71 and A.RENEWABLE_EF_KG_PER_KWH == 0.0 and A.PLACEHOLDER_EF["IN"] == 0.71
    L = ledger()
    assert L.auth["NP-HYDRO-001"].project_ef_kg_per_kwh == 0.0
    b = L.issue("NP-HYDRO-001", ["p0"], 2026)
    assert b.qty == int(5000 * (0.71 - 0.0))
    L2 = ITMOLedger(); L2.authorize(Authorization("GAS", "NP", 2026, 2026, 1e6, project_ef_kg_per_kwh=0.40))       # a 0.40 kg/kWh project only gets the difference
    L2.receipt("g", "NP", "IN", 1000.0, "t", "GAS")
    assert L2.issue("GAS", ["g"], 2026).qty == int(1000 * (0.71 - 0.40))


def _used_ledger():
    L = ledger(cap=1e6)
    b = L.issue("NP-HYDRO-001", ["p0", "p1", "p2"], 2026)
    f = L.first_transfer(b, "IN", 6000, year=2026)
    L.use_ndc(f, 2030)
    return L


def test_reconciliation_csv_roundtrip_hash_chain_and_tamper_detection(tmp_path):
    from gridos.l3_packets import article6 as A
    L = _used_ledger()
    out = A.export_reconciliation_csv(L, str(tmp_path / "r.csv"))
    assert out["rows"] == 2 and A.verify_reconciliation_csv(str(tmp_path / "r.csv"))["ok"]
    text = (tmp_path / "r.csv").read_text()
    (tmp_path / "bad.csv").write_text(text.replace("6000", "6001", 1))
    assert not A.verify_reconciliation_csv(str(tmp_path / "bad.csv"))["ok"]
    lines = text.splitlines()
    (tmp_path / "gap.csv").write_text("\n".join([lines[0]] + lines[2:]) + "\n")
    assert not A.verify_reconciliation_csv(str(tmp_path / "gap.csv"))["ok"]
    j = __import__("json").loads(A.export_reconciliation_json(L))
    assert j["schema"] == A.RECON_HEADERS and len(j["records"]) == 2 and j["records"][0]["row_hash"] != j["records"][1]["row_hash"]


def test_registry_style_headers_and_one_to_one_fingerprint_matching(tmp_path):
    from gridos.l3_packets import article6 as A
    L = _used_ledger()
    hm = {"serial_from": "Serial Number From", "serial_to": "Serial Number To", "quantity_tco2e": "Quantity (tCO2e)", "activity_id": "Project ID", "host_country": "Host Country", "vintage": "Vintage"}
    A.export_reconciliation_csv(L, str(tmp_path / "reg.csv"), header_map=hm)
    assert "Serial Number From" in (tmp_path / "reg.csv").read_text().splitlines()[0]
    assert A.verify_reconciliation_csv(str(tmp_path / "reg.csv"), header_map=hm)["ok"]
    r = A.match_registry_csv(L, str(tmp_path / "reg.csv"), hm)
    assert r["one_to_one"] and r["matched"] == 2
    lines = (tmp_path / "reg.csv").read_text().splitlines()
    (tmp_path / "short.csv").write_text("\n".join(lines[:2]) + "\n")
    r2 = A.match_registry_csv(L, str(tmp_path / "short.csv"), hm)
    assert not r2["one_to_one"] and r2["only_in_ledger"] == [2]
