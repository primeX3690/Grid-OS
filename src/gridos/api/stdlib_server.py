"""REST + server-sent-events adapter for ``gridos.service`` using ONLY the Python standard library (no FastAPI, no pip install): works on an offline laptop.

    python -m gridos.api.stdlib_server --port 8081                       # loopback only, no token needed
    GRIDOS_API_TOKEN=... python -m gridos.api.stdlib_server --host 0.0.0.0     # any other host requires a token

Endpoints (JSON):  GET /v1/health (open) | /v1/catalog | /v1/status | /v1/events?count=N&interval=S (text/event-stream)
                   POST /v1/measurements {"points":[{"quantity","sensor","value","ts"?,"unit"?}]} | /v1/link {"up":bool} | /v1/command {"envelope":{...},"cosign":{...}?} | /v1/scenario/<name>
Bearer token in ``Authorization``; compared in constant time. Request bodies are limited to 1 MB. No TLS here: put it behind the utility's TLS terminator / VPN (documented in docs/INTEGRATION.md).
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gridos.service import GridOSService, ServiceError

MAX_BODY = 1_000_000


def make_server(service: GridOSService, host: str = "127.0.0.1", port: int = 8081, token: str | None = None) -> ThreadingHTTPServer:
    if not token and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("a token is required to listen on anything but loopback (set GRIDOS_API_TOKEN)")

    class H(BaseHTTPRequestHandler):
        server_version = "gridos"

        def log_message(self, *a):                                  # quiet; the integrator's reverse proxy keeps access logs
            pass

        def _send(self, code: int, obj) -> None:
            b = json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers()
            self.wfile.write(b)

        def _authed(self) -> bool:
            if not token:
                return True
            got = self.headers.get("Authorization", "")
            return got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), token.encode())

        def _body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ServiceError("bad Content-Length")
            if n < 0 or n > MAX_BODY:
                raise ServiceError("body too large (limit 1 MB)")
            try:
                o = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, UnicodeDecodeError):
                raise ServiceError("body is not valid JSON")
            if not isinstance(o, dict):
                raise ServiceError("body must be a JSON object")
            return o

        def do_GET(self):
            path, _, qs = self.path.partition("?")
            if path == "/v1/health":
                return self._send(200, {"ok": True, "service": "gridos", "version": service.catalog()["version"], **service.operation_status()})
            if not self._authed():
                return self._send(401, {"error": "unauthorised"})
            try:
                if path == "/v1/catalog":
                    return self._send(200, service.catalog())
                if path == "/v1/status":
                    return self._send(200, service.status())
                if path == "/v1/events":
                    q = dict(p.split("=", 1) for p in qs.split("&") if "=" in p)
                    count, interval = min(int(q.get("count", "30")), 3600), max(0.05, min(float(q.get("interval", "1")), 60.0))
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers()
                    for _ in range(count):
                        self.wfile.write(b"event: status\ndata: " + json.dumps(service.status(), default=str).encode() + b"\n\n"); self.wfile.flush()
                        time.sleep(interval)
                    return None
                return self._send(404, {"error": "not found"})
            except (ServiceError, ValueError) as e:
                return self._send(400, {"error": str(e)})
            except (BrokenPipeError, ConnectionResetError):
                return None

        def do_POST(self):
            if not self._authed():
                return self._send(401, {"error": "unauthorised"})
            try:
                if self.path == "/v1/measurements":
                    return self._send(200, service.ingest(self._body().get("points")))
                if self.path == "/v1/link":
                    return self._send(200, service.link(bool(self._body().get("up", True))))
                if self.path == "/v1/command":
                    b = self._body()
                    if not isinstance(b.get("envelope"), dict):
                        raise ServiceError("envelope object required")
                    return self._send(200, service.command(b["envelope"], b.get("cosign")))
                if self.path.startswith("/v1/scenario/"):
                    return self._send(200, service.run_scenario(self.path.rsplit("/", 1)[1]))
                return self._send(404, {"error": "not found"})
            except ServiceError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:                                  # an engine fault must not kill the listener or leak a traceback
                return self._send(500, {"error": f"internal error: {type(e).__name__}"})

    return ThreadingHTTPServer((host, port), H)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8081); ap.add_argument("--region", default=None)
    a = ap.parse_args(argv)
    from gridos import regionconf as R
    svc = GridOSService(R.load_region_config(region=a.region))
    srv = make_server(svc, a.host, a.port, os.environ.get("GRIDOS_API_TOKEN"))
    print(f"GRID-OS service on http://{a.host}:{a.port}/v1/health  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
