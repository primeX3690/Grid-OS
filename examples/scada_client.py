"""Example: how a utility's SCADA/EMS gateway talks to GRID-OS. Standard library only.

    terminal 1:  python -m gridos.api.stdlib_server --port 8081
    terminal 2:  python examples/scada_client.py http://127.0.0.1:8081

It pushes three redundant frequency readings (one gradually lying), asks for the supervisor's decision, then cuts the link and shows the mode change.
Replace ``push`` with your protocol gateway (IEC 104, DNP3, OPC UA ...): the JSON contract is what stays the same.
"""
import json
import sys
import time
import urllib.request


def call(base, path, body=None, token=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def main(base="http://127.0.0.1:8081", token=None):
    print("health:", call(base, "/v1/health"))
    for i in range(5):
        t = time.time()
        pts = [{"quantity": "frequency", "sensor": s, "value": 50.0 + d, "ts": t} for s, d in (("pmu1", 0.0), ("pmu2", 0.003), ("pmu3", 0.6 if i >= 3 else -0.002))]
        r = call(base, "/v1/measurements", {"points": pts}, token)
        print(f"step {i}: mode={r['decision']['mode']:9s} trusted f={r['decision']['values'].get('frequency')} reasons={r['decision']['reasons'][:1]}")
        time.sleep(0.2)
    print("link cut ->", call(base, "/v1/link", {"up": False}, token)["mode"])
    print("status:", json.dumps(call(base, "/v1/status", None, token))[:200], "...")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["http://127.0.0.1:8081"]))
