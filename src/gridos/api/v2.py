"""Dashboard v2 API: login/roles, scenario validation and run, live WebSocket streaming with operator event injection.

  POST /api/v2/login                      {username, password} -> bearer token + role
  GET  /api/v2/me                         (viewer+)
  GET/POST/DELETE /api/v2/users           (admin)
  GET  /api/v2/scenario/template          (viewer+)
  POST /api/v2/scenario/validate          (operator+)
  POST /api/v2/scenario/run               (operator+)   -> decimated frames + summary
  WS   /ws/v2/stream                      first message {"type":"auth","token":...}, then {"type":"start","scenario":{...},"speed":10}
                                          viewer: watch only; operator: also {"type":"inject","event":{...}}; {"type":"stop"} ends the run
Legacy GET endpoints of v0.6 stay open unless GRIDOS_AUTH=strict, which puts them behind the viewer role.
"""
from __future__ import annotations

import asyncio
import os
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from .auth import ROLES, AuthError, LoginThrottle, TokenService, UserStore, secret_env
from .scenario_builder import TEMPLATE, EventSpec, Run, ScenarioSpec, run_to_end

router = APIRouter()
state = {"users": UserStore(os.environ.get("GRIDOS_USERS")), "tokens": TokenService(), "throttle": LoginThrottle(), "streams": 0, "max_streams": 4}


def configure(users_path: str | None = None, secret: str | None = None, iters: int | None = None, ttl_s: int | None = None, clock=None, max_streams: int = 4) -> None:
    state["users"] = UserStore(users_path, iters)
    state["tokens"] = TokenService(secret, ttl_s, **({"clock": clock} if clock else {}))
    state["throttle"] = LoginThrottle(**({"clock": clock} if clock else {}))
    state["streams"], state["max_streams"] = 0, max_streams


def bootstrap_admin() -> None:
    pw = secret_env("GRIDOS_ADMIN_PASSWORD") or None
    if pw and not state["users"].users:
        state["users"].add("admin", pw, "admin")


def _claims(authorization: str | None) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    try:
        return state["tokens"].verify(authorization[7:].strip())
    except AuthError as e:
        raise HTTPException(401, str(e), headers={"WWW-Authenticate": "Bearer"})


def require(role: str):
    def dep(authorization: Annotated[str | None, Header()] = None) -> dict:
        c = _claims(authorization)
        if ROLES[c["role"]] < ROLES[role]:
            raise HTTPException(403, f"requires role {role}")
        return c
    return dep


class Login(BaseModel):
    username: str
    password: str


class NewUser(BaseModel):
    username: str
    password: str
    role: str


@router.post("/api/v2/login")
def login(b: Login):
    th = state["throttle"]
    if th.blocked(b.username):
        raise HTTPException(429, "too many failed attempts; try again later")
    role = state["users"].check(b.username, b.password)
    th.record(b.username, role is not None)
    if role is None:
        raise HTTPException(401, "invalid credentials")
    tok, exp = state["tokens"].issue(b.username, role)
    return {"token": tok, "role": role, "expires": exp}


@router.get("/api/v2/me")
def me(c: dict = Depends(require("viewer"))):
    return {"user": c["sub"], "role": c["role"], "expires": c["exp"]}


@router.get("/api/v2/users")
def users(c: dict = Depends(require("admin"))):
    return state["users"].listing()


@router.post("/api/v2/users", status_code=201)
def add_user(b: NewUser, c: dict = Depends(require("admin"))):
    try:
        state["users"].add(b.username, b.password, b.role)
    except AuthError as e:
        raise HTTPException(400, str(e))
    return {"user": b.username, "role": b.role}


@router.delete("/api/v2/users/{name}")
def del_user(name: str, c: dict = Depends(require("admin"))):
    u = state["users"]
    if name == c["sub"]:
        raise HTTPException(400, "an admin cannot delete themselves")
    if u.users.get(name, {}).get("role") == "admin" and u.admins() <= 1:
        raise HTTPException(400, "cannot remove the last admin")
    if not u.remove(name):
        raise HTTPException(404, "no such user")
    return {"removed": name}


@router.get("/api/v2/scenario/template")
def template(c: dict = Depends(require("viewer"))):
    return TEMPLATE


def _spec(raw: dict) -> ScenarioSpec:
    try:
        return ScenarioSpec.model_validate(raw)
    except ValidationError as e:
        raise HTTPException(422, [{"where": ".".join(str(x) for x in err["loc"]), "problem": err["msg"]} for err in e.errors()])


@router.post("/api/v2/scenario/validate")
def validate(raw: dict, c: dict = Depends(require("operator"))):
    s = _spec(raw)
    return {"ok": True, "areas": len(s.areas), "events": len(s.events), "duration_s": s.duration_s}


@router.post("/api/v2/scenario/run")
def run(raw: dict, c: dict = Depends(require("operator"))):
    return run_to_end(_spec(raw))


async def _recv(ws: WebSocket, timeout: float | None = None) -> dict:
    msg = await asyncio.wait_for(ws.receive_json(), timeout)
    if not isinstance(msg, dict):
        raise ValueError("message must be an object")
    return msg


@router.websocket("/ws/v2/stream")
async def stream(ws: WebSocket):
    access = getattr(ws.app.state, "edition_access", None)
    if access is not None and not access.describe()["full_workbench"]:
        await ws.close(4403)
        return
    await ws.accept()
    try:
        msg = await _recv(ws, 5.0)
        if msg.get("type") != "auth":
            await ws.send_json({"type": "error", "code": "auth_required"}); await ws.close(4401); return
        try:
            claims = state["tokens"].verify(str(msg.get("token", "")))
        except AuthError as e:
            await ws.send_json({"type": "error", "code": "auth_failed", "detail": str(e)}); await ws.close(4401); return
        await ws.send_json({"type": "auth_ok", "user": claims["sub"], "role": claims["role"]})
        start = await _recv(ws, 30.0)
        if start.get("type") != "start":
            await ws.send_json({"type": "error", "code": "expected_start"}); await ws.close(4400); return
        if ROLES[claims["role"]] < ROLES["viewer"]:
            await ws.close(4403); return
        if state["streams"] >= state["max_streams"]:
            await ws.send_json({"type": "error", "code": "too_many_streams"}); await ws.close(4429); return
        try:
            spec = ScenarioSpec.model_validate(start.get("scenario") or TEMPLATE)
        except ValidationError as e:
            await ws.send_json({"type": "error", "code": "invalid_scenario", "detail": [x["msg"] for x in e.errors()][:5]}); await ws.close(4422); return
        if ROLES[claims["role"]] < ROLES["operator"] and start.get("scenario") is not None:
            await ws.send_json({"type": "error", "code": "forbidden", "detail": "viewers can only watch the template scenario"}); await ws.close(4403); return
        speed = float(min(max(start.get("speed", 10.0), 0.1), 200.0))
        frame_dt = 0.1
        state["streams"] += 1
        try:
            r = Run(spec)
            q: asyncio.Queue = asyncio.Queue()

            async def reader():
                try:
                    while True:
                        await q.put(await ws.receive_json())
                except Exception:
                    await q.put({"type": "stop"})
            task = asyncio.create_task(reader())
            await ws.send_json({"type": "started", "scenario": spec.name, "duration_s": spec.duration_s})
            while not r.done:
                while not q.empty():
                    m = q.get_nowait()
                    if not isinstance(m, dict):
                        continue
                    if m.get("type") == "stop":
                        task.cancel(); await ws.send_json({"type": "stopped", **r.summary()}); await ws.close(); return
                    if m.get("type") == "inject":
                        if ROLES[claims["role"]] < ROLES["operator"]:
                            await ws.send_json({"type": "error", "code": "forbidden", "detail": "inject requires operator"}); continue
                        try:
                            ev = EventSpec.model_validate({**m.get("event", {}), "t": r.t})
                            msg_ = r.inject(ev)
                            await ws.send_json({"type": "injected", "t": round(r.t, 2), "detail": msg_})
                        except (ValidationError, KeyError, ValueError, IndexError, StopIteration) as e:
                            await ws.send_json({"type": "error", "code": "invalid_event", "detail": str(e)[:200]})
                await ws.send_json(r.advance(frame_dt))
                await asyncio.sleep(frame_dt / speed if speed < 200 else 0)
            task.cancel()
            await ws.send_json(r.summary())
            await ws.close()
        finally:
            state["streams"] -= 1
    except (WebSocketDisconnect, asyncio.TimeoutError):
        return
    except (ValueError, KeyError):
        try:
            await ws.close(4400)
        except Exception:
            pass
