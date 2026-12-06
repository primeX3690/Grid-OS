"""Reference 'external communication simulator' speaking the GRID-OS co-simulation frames over real UDP sockets.

An ns-3 application or OMNeT++ module must implement exactly this: receive DATA frames on channel 0 (telemetry) and ACK
them, answer EVERY step with a DATA frame on channel 1 (command dict, or {"noop": true}) with the same step id, retransmit until ACKed, ignore duplicates,
reject frames whose CRC32 fails (frame layout: gridos/cosim/protocol.py, docs/COSIM.md).
Run:  python tools/external_comm_sim_example.py <power_federate_udp_port>
"""
import json
import sys
import time

sys.path.insert(0, "src")
from gridos.cosim.link import UdpEndpoint  # noqa: E402


def decide(tel: dict):
    over = [i for i, x in enumerate(tel.get("loading") or []) if x and x > 125.0]
    return {"shed": True, "lines": over} if over else {"noop": True}


def main(peer_port: int, seconds: float = 60.0) -> None:
    ep = UdpEndpoint(peer_port, send_channel=1, recv_channel=0)
    print("comm federate listening on UDP", ep.port, flush=True)
    t0, handled = time.monotonic(), 0
    while time.monotonic() - t0 < seconds:
        ep.pump()
        while ep.inbox:
            step, payload, _ = ep.inbox.pop(0)
            ep.send(step, json.dumps(decide(json.loads(payload))).encode())
            handled += 1
    print("steps handled:", handled, "duplicates dropped:", ep.rx.duplicates, "corrupt rejected:", ep.rx.corrupt_rejected)


if __name__ == "__main__":
    main(int(sys.argv[1]))
