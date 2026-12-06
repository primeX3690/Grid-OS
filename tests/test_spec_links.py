"""Design-note part 3: the four inter-layer links."""
from gridos.common.types import EnergyPacket, Priority
from gridos.interlayer.l1_l2 import TelemetryPipeline, tamper_detected
from gridos.interlayer.l2_l3 import SecurePacketValidator, alternate_path, ledger_picture
from gridos.interlayer.l3_l4 import ControlInterrupt
from gridos.interlayer.l4_l5 import Advisory, AdvisoryEngine, MacroPoller
from gridos.l1_twin.area import Area
from gridos.l2_mesh.mesh import MeshNetwork
from gridos.l3_packets.header import PacketHeader
from gridos.l4_ai.storage_alloc import StorageAllocator, StorageUnit
from gridos.l5_intel.fleet import EdgeUpdater, FleetAuthority, UpdateError
from gridos.sim.scenarios import _settle, build_demo_area


def _mesh(names=("IN", "NP", "BD", "AE")):
    m = MeshNetwork(seed=3)
    for n in names:
        m.add_node(n)
    for a, b in [("IN", "NP"), ("IN", "BD"), ("NP", "BD"), ("IN", "AE")]:
        if a in names and b in names:
            m.connect(a, b, 0.01)
    m.discover()
    return m


def _publish_state(m, t=2.0):
    m.publish("IN", "topology", {"ties": [{"a": "IN", "b": "NP", "cap_mw": 300, "km": 300}, {"a": "IN", "b": "BD", "cap_mw": 200, "km": 500},
                                          {"a": "NP", "b": "BD", "cap_mw": 80, "km": 400}]}, t)
    for a, g, l in [("IN", 1500, 1000), ("NP", 150, 340), ("BD", 300, 520), ("AE", 900, 800)]:
        m.publish(a, "area_state", {"area": a, "gen_mw": g, "load_mw": l, "reserve_mw": 0.0}, t)
    for r in range(10):
        m.tick(t + r * 0.001)
    m.anti_entropy()


# ----------------------------------------------------------------------------- L1 -> L2
def test_state_vector_stream_is_replicated_and_immutable():
    m = _mesh()
    pl = TelemetryPipeline(m, "IN", lambda t: {"f_hz": 50.0 - 0.01 * t, "p_mw": 100.0}, period_ms=20.0)
    st = pl.run(0.0, 1.0)
    assert st.samples == 50 and st.tx == 50
    assert st.replicas_min == len(m.nodes)                                  # every ledger node holds every sample
    assert all(tamper_detected(m, "NP", tid) for tid in pl.tx_ids[:10])     # an edited stored value fails validation
    assert st.publish_us_mean < 20_000


def test_pipeline_period_is_limited_to_10_to_50_ms_and_batching_reduces_signatures():
    m = _mesh()
    for bad in (5.0, 80.0):
        try:
            TelemetryPipeline(m, "IN", lambda t: {}, bad); assert False
        except ValueError:
            pass
    pl = TelemetryPipeline(m, "IN", lambda t: {"f_hz": 50.0}, 10.0, samples_per_tx=5)
    st = pl.run(0.0, 1.0)
    assert st.samples == 100 and st.tx == 20


# ----------------------------------------------------------------------------- L2 -> L3
def test_packets_are_built_only_from_ledger_records_and_headers_verify():
    m = _mesh(); _publish_state(m)
    v = SecurePacketValidator(m, "BD")
    out = v.packets(2.5)
    pic = out["picture"]
    assert pic.surplus == {"IN": 500.0, "AE": 100.0} and pic.deficit == {"BD": 220.0, "NP": 190.0}
    assert {(p.source, p.dest) for _, p in out["packets"]} == {("IN", "BD"), ("IN", "NP")}
    for h, p in out["packets"]:
        h2 = PacketHeader.unpack(h.pack(v.reg), v.reg)
        assert h2.verify(v.reg, m.nodes[p.source].ident.public) and h2.src == p.source and h2.dst == p.dest


def test_stale_and_quarantined_records_are_ignored():
    m = _mesh(); _publish_state(m)
    assert not ledger_picture(m, "BD", 100.0, max_age_s=5.0).surplus           # everything is stale by t=100
    m.nodes["BD"].ledger.quarantined.add("NP")                                  # BD's replica distrusts NP's issuer key
    pic = ledger_picture(m, "BD", 2.5)
    assert "NP" not in pic.deficit and pic.rejected["quarantined"] >= 1
    assert "BD" in pic.deficit                                                   # others are unaffected


def test_isolated_network_gets_alternate_discovery_path_or_withholds():
    m = _mesh(); _publish_state(m)
    assert alternate_path(m, "NP", "BD") == ["NP", "BD"]
    m.nodes["NP"].alive = True
    m.g.remove_edge("NP", "BD")
    assert alternate_path(m, "NP", "BD") == ["NP", "IN", "BD"]               # L2 finds the way around
    m.kill("IN")
    assert alternate_path(m, "NP", "BD") is None
    out = SecurePacketValidator(m, "BD").packets(2.6)
    assert out["withheld"] and not out["packets"]


# ----------------------------------------------------------------------------- L3 -> L4
def test_overflow_triggers_route_change_and_storage_trigger():
    m = _mesh(); _publish_state(m)
    out = SecurePacketValidator(m, "BD").packets(2.5)
    pk, sur = [p for _, p in out["packets"]], dict(out["picture"].surplus)
    storage = {"BD": StorageAllocator([StorageUnit("bd-bess", 100, 200, soc=0.8)]), "NP": StorageAllocator([StorageUnit("np-bess", 100, 200, soc=0.8)])}
    ci = ControlInterrupt(out["router"], storage)
    rep = ci.poll(pk, sur)
    assert rep.triggered and "ROUTE_CHANGE" in {c.kind for c in rep.commands}
    assert rep.after.delivered_mw >= rep.before.delivered_mw - 1e-6 and rep.latency_us < 100_000


def test_healthy_routes_are_not_interrupted():
    m = _mesh(); _publish_state(m)
    out = SecurePacketValidator(m, "BD").packets(2.5)
    small = [EnergyPacket("IN", "NP", 50.0, 900.0, Priority.NORMAL)]
    rep = ControlInterrupt(out["router"]).poll(small, {"IN": 500.0})
    assert not rep.triggered and rep.commands == []


def test_unmet_demand_pulls_in_local_storage():
    m = _mesh(); _publish_state(m)
    out = SecurePacketValidator(m, "BD").packets(2.5)
    pk = [EnergyPacket("IN", "NP", 400.0, 900.0, Priority.NORMAL)]          # more than the IN-NP corridors can carry
    storage = {"NP": StorageAllocator([StorageUnit("np-bess", 200, 400, soc=0.9)])}
    rep = ControlInterrupt(out["router"], storage).poll(pk, {"IN": 800.0})
    assert rep.triggered and rep.before.unmet                                  # routing alone leaves demand unserved
    trig = [c for c in rep.commands if c.kind == "STORAGE_TRIGGER"]
    assert trig and trig[0].target == "NP" and abs(trig[0].value - sum(rep.before.unmet.values())) < 1e-6
    assert rep.unmet_after_mw == 0.0


# ----------------------------------------------------------------------------- L4 <-> L5
def test_macro_polling_period_and_snapshots():
    a = build_demo_area("X")
    _settle(a, None, 0.1, 30)
    p = MacroPoller({"X": a}, period_s=5.0)
    assert len(p.poll(0.0)) == 1 and p.poll(2.0) == [] and len(p.poll(5.0)) == 1
    for bad in (0.5, 120.0):
        try:
            MacroPoller({"X": a}, bad); assert False
        except ValueError:
            pass
    s = p.history[0]
    assert s.area == "X" and 0 < s.renewable_share <= 1 and s.soc_mean == 0.7


def test_forecast_advisory_becomes_a_signed_bounded_config_update():
    auth = FleetAuthority()
    edge = EdgeUpdater("dubai-1", auth.public)
    eng = AdvisoryEngine(auth)
    adv = Advisory("DUBAI", "SOLAR_DROP", 0.20, 2.0, "solar -20% in 2 h")
    small = eng.bundle_for(adv, 0.30, 100.0)
    big = eng.bundle_for(Advisory("DUBAI", "SOLAR_DROP", 0.50, 2.0), 0.90, 100.0)
    assert big.params["reserve_margin"] > small.params["reserve_margin"] > 0.10
    assert big.params["storage_soc_target"] > small.params["storage_soc_target"] and big.params["storage_soc_target"] <= 0.9
    b = eng.push(adv, 0.30, edge, 100.0)
    assert edge.params["reserve_margin"] == b.params["reserve_margin"] and b.valid_until_s == 100.0 + 5 * 3600.0
    absurd = AdvisoryEngine(auth, base_reserve=0.45, base_soc_target=0.85).bundle_for(Advisory("X", "SOLAR_DROP", 1.0, 1.0), 1.0, 0.0)
    assert absurd.params["reserve_margin"] <= 0.5 and absurd.params["storage_soc_target"] <= 0.9
    forged = FleetAuthority("other").issue({"reserve_margin": 0.3}, now=1.0)
    try:
        edge.apply(forged, 2.0); assert False
    except UpdateError:
        pass
