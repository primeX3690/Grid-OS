"""ns-3 as the network model of the co-simulation (real ns-3 discrete-event simulator, Python/cppyy bindings).

`Ns3Link` has the same `transmit(now, bytes) -> [(arrival_time, bytes)]` interface as `SimLink`, so it plugs straight into
`ReliableChannel` / `CoSimMaster`. Each frame is sent through a simulated ns-3 point-to-point link (data rate, propagation
delay, packet error model, serialization and queueing are ns-3's); the frame bytes ride alongside keyed by a packet id carried
in the ns-3 packet payload. Duplication and bit corruption are not ns-3 features, so the wrapper adds them (Python RNG).
ns-3's clock is global: call `reset_world()` before building links for a new run. Loss patterns are deterministic
(explicit RNG streams keyed by run and link index), so results do not depend on what ran earlier in the process.
Install:  pip install ns3     (ns-3 3.44 wheel; prints harmless cling warnings on import)
"""
from __future__ import annotations

import atexit
import itertools
import random

_CPP = r'''
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include <vector>
#include <cstring>
using namespace ns3;
struct GridosNs3Link {
  NodeContainer nodes; Ptr<Socket> tx; Ptr<Socket> rx;
  std::vector<uint32_t> ids; std::vector<double> times;
  static void OnRecv(GridosNs3Link* self, Ptr<Socket> s) {
    Ptr<Packet> p;
    while ((p = s->Recv())) { uint32_t id = 0; p->CopyData((uint8_t*)&id, 4);
      self->ids.push_back(id); self->times.push_back(Simulator::Now().GetSeconds()); }
  }
  void Setup(double delay_s, double loss, double rate_bps, uint32_t run, uint32_t subnet, int64_t stream) {
    RngSeedManager::SetSeed(7); RngSeedManager::SetRun(run);
    nodes.Create(2);
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate((uint64_t)rate_bps)));
    p2p.SetChannelAttribute("Delay", TimeValue(Seconds(delay_s)));
    NetDeviceContainer dev = p2p.Install(nodes);
    Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
    em->SetAttribute("ErrorRate", DoubleValue(loss));
    em->SetAttribute("ErrorUnit", StringValue("ERROR_UNIT_PACKET"));
    em->AssignStreams(stream);                      // explicit stream: loss pattern is reproducible regardless of process history
    dev.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(em));
    InternetStackHelper st; st.Install(nodes);
    Ipv4AddressHelper a; char base[32]; snprintf(base, sizeof(base), "10.%u.0.0", subnet);
    a.SetBase(base, "255.255.255.0"); Ipv4InterfaceContainer ifc = a.Assign(dev);
    TypeId tid = TypeId::LookupByName("ns3::UdpSocketFactory");
    rx = Socket::CreateSocket(nodes.Get(1), tid); rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), 9000));
    rx->SetRecvCallback(MakeBoundCallback(&GridosNs3Link::OnRecv, this));
    tx = Socket::CreateSocket(nodes.Get(0), tid); tx->Connect(InetSocketAddress(ifc.GetAddress(1), 9000));
  }
  void DoSend(uint32_t id, uint32_t size) { std::vector<uint8_t> buf(size, 0); memcpy(buf.data(), &id, 4); tx->Send(Create<Packet>(buf.data(), size)); }
  void SendAt(double t_abs, uint32_t id, uint32_t size) {
    Simulator::Schedule(Seconds(t_abs - Simulator::Now().GetSeconds()), &GridosNs3Link::DoSend, this, id, size); }
  static void RunTo(double t_abs) { Simulator::Stop(Seconds(t_abs - Simulator::Now().GetSeconds())); Simulator::Run(); }
  static double Now() { return Simulator::Now().GetSeconds(); }
};
'''

_ns = None
_cls = None
_gen = 0
_subnet = itertools.count(1)
_pid = itertools.count(1)


def _load():
    global _ns, _cls
    if _ns is None:
        from ns import ns          # raises ImportError if the ns3 wheel is missing
        ns.cppyy.cppdef(_CPP)
        _ns, _cls = ns, ns.cppyy.gbl.GridosNs3Link
        atexit.register(lambda: _ns.Simulator.Destroy())
    return _ns, _cls


def available() -> bool:
    try:
        _load()
        return True
    except Exception:
        return False


def reset_world() -> None:
    """Fresh ns-3 clock/topology (call before creating the links of a new run)."""
    global _gen, _subnet
    ns, _ = _load()
    ns.Simulator.Destroy()
    _gen += 1
    _subnet = itertools.count(1)


class Ns3Link:
    def __init__(self, delay_ms: float = 20.0, loss: float = 0.0, rate_bps: float = 5e6, run: int = 1,
                 dup: float = 0.0, corrupt: float = 0.0, seed: int = 0, margin_s: float = 0.01):
        ns, cls = _load()
        self.gen, self.delay, self.rate, self.margin = _gen, delay_ms / 1000.0, rate_bps, margin_s
        self.h = cls()
        sub = next(_subnet)
        self.h.Setup(self.delay, loss, rate_bps, run, sub, int(run) * 100 + sub)
        self.dup, self.corrupt, self.rng = dup, corrupt, random.Random(seed)
        self.store: dict = {}
        self._read = 0
        self.sent = self.received = 0

    def transmit(self, now: float, data: bytes) -> list[tuple[float, bytes]]:
        if self.gen != _gen:
            raise RuntimeError("stale Ns3Link: reset_world() was called after it was created")
        _, cls = _load()
        t = max(now, cls.Now())                                     # ns-3's clock is authoritative
        pid = next(_pid)
        self.store[pid] = data
        size = max(len(data), 8)
        self.h.SendAt(t, pid, size)
        cls.RunTo(t + self.delay + size * 8.0 / self.rate + self.margin)
        out = []
        n = self.h.ids.size()
        while self._read < n:
            i, ta = int(self.h.ids[self._read]), float(self.h.times[self._read])
            self._read += 1
            raw = self.store.pop(i, None)
            if raw is None:
                continue
            copies = 2 if self.rng.random() < self.dup else 1
            for _ in range(copies):
                b = bytearray(raw)
                if self.rng.random() < self.corrupt:
                    b[self.rng.randrange(len(b))] ^= 1 << self.rng.randrange(8)
                out.append((ta, bytes(b)))
            self.received += 1
        self.sent += 1
        return out
