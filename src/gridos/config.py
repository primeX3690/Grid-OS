"""Validated configuration (TOML) for a bare-metal deployment: system frequency, HIL analog outputs, multi-core, carbon ledger, API.

`load_config(path)` reads a TOML file (stdlib `tomllib`), applies environment overrides `GRIDOS__<SECTION>__<KEY>=value`, checks every field (types, ranges, allowed values,
cross-field rules such as 60 Hz thresholds) and returns a frozen `Config`; an invalid file raises `ConfigError` listing every problem at once. Files live in configs/:
gridos.toml (production bare-metal), dev.toml, ci.toml. Secrets (API signing key, user passwords) are never in these files: they come from the environment / secret store.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from typing import Literal, cast

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

OperationMode = Literal["SHADOW_READONLY", "ADVISORY", "CLOSED_LOOP"]
DEFAULT_OPERATION_MODE: OperationMode = "SHADOW_READONLY"
OPERATION_MODES = ("SHADOW_READONLY", "ADVISORY", "CLOSED_LOOP")
SHADOW_BANNER = "SHADOW MODE: READ-ONLY (0% CONTROL RISK)"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class SystemCfg:
    freq_hz: int = 50
    base_mva: float = 100.0
    f_over_hz: float | None = None          # None = 50.5 / 60.5 by system frequency
    f_under_hz: float | None = None         # None = 49.2 / 59.2
    case: str = "newengland39"


@dataclass(frozen=True)
class HilCfg:
    enabled: bool = False
    module: str = "OP5330"                  # OP5330 | OP5340 | GTAO
    v_range: float = 10.0
    bits: int = 16
    backend: str = "loopback"               # loopback | udp | file
    host: str = "127.0.0.1"
    port: int = 50501
    capture_path: str = "hil_capture.csv"
    step_s: float = 1e-3
    cpu: int | None = None                  # pin the loop to this core (isolcpus)
    fifo_priority: int | None = None        # SCHED_FIFO priority 1-99 (needs CAP_SYS_NICE)
    fail_policy: str = "hold"               # hold | zero
    max_consecutive_errors: int = 3
    watchdog_s: float | None = 0.5
    kv_ll: float = 500.0
    i_full_scale_ka: float = 25.0


@dataclass(frozen=True)
class ParallelCfg:
    workers: int = 0                        # 0 = all cores (or GRIDOS_WORKERS)
    backend: str = "process"                # process | thread | serial
    chunk: int = 0                          # 0 = automatic


@dataclass(frozen=True)
class LedgerCfg:
    path: str = "ledger.json"
    grid_ef_kg_per_kwh_in: float = 0.71
    renewable_ef_kg_per_kwh: float = 0.0
    conservative_factor: float = 1.0
    registry_header_map: dict = field(default_factory=dict)      # {our column: registry column} for reconciliation exports


@dataclass(frozen=True)
class ApiCfg:
    host: str = "0.0.0.0"
    port: int = 8080
    auth: str = "strict"                    # strict | open
    token_ttl_s: int = 3600


@dataclass(frozen=True)
class Config:
    system: SystemCfg = SystemCfg()
    hil: HilCfg = HilCfg()
    parallel: ParallelCfg = ParallelCfg()
    ledger: LedgerCfg = LedgerCfg()
    api: ApiCfg = ApiCfg()
    operation_mode: OperationMode = "SHADOW_READONLY"


def validate_operation_mode(mode: object) -> OperationMode:
    if mode not in OPERATION_MODES:
        raise ConfigError(f"operation_mode must be one of {OPERATION_MODES}")
    return cast(OperationMode, mode)


def operation_status(mode: OperationMode) -> dict:
    banner = {
        "SHADOW_READONLY": SHADOW_BANNER,
        "ADVISORY": "ADVISORY MODE: READ-ONLY",
        "CLOSED_LOOP": "CLOSED LOOP: CONTROL ENABLED",
    }[mode]
    return {"operation_mode": mode, "operation_banner": banner,
            "control_writes_enabled": mode == "CLOSED_LOOP",
            "hardware_interlock_verified": False}


def _coerce(cur, raw: str):
    if isinstance(cur, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(cur, int):
        return int(raw)
    if isinstance(cur, float):
        return float(raw)
    if cur is None:
        try:
            return int(raw) if raw.lstrip("-").isdigit() else float(raw)
        except ValueError:
            return raw
    return raw


def _validate(c: Config) -> list[str]:
    e = []
    s, h, p, l, a = c.system, c.hil, c.parallel, c.ledger, c.api
    if s.freq_hz not in (50, 60):
        e.append("system.freq_hz must be 50 or 60")
    if s.base_mva <= 0:
        e.append("system.base_mva must be > 0")
    fo, fu = (s.f_over_hz if s.f_over_hz is not None else (50.5 if s.freq_hz == 50 else 60.5)), (s.f_under_hz if s.f_under_hz is not None else (49.2 if s.freq_hz == 50 else 59.2))
    if not (s.freq_hz < fo < s.freq_hz + 3) or not (s.freq_hz - 3 < fu < s.freq_hz):
        e.append(f"frequency trips {fu}/{fo} Hz are not around {s.freq_hz} Hz")
    if h.module not in ("OP5330", "OP5340", "GTAO"):
        e.append("hil.module must be OP5330, OP5340 or GTAO")
    if h.bits not in (12, 16):
        e.append("hil.bits must be 12 or 16")
    if not 1.0 <= h.v_range <= 20.0:
        e.append("hil.v_range must be within 1-20 V")
    if h.backend not in ("loopback", "udp", "file"):
        e.append("hil.backend must be loopback, udp or file")
    if not 1 <= h.port <= 65535:
        e.append("hil.port out of range")
    if not 1e-6 <= h.step_s <= 1.0:
        e.append("hil.step_s must be within 1 us - 1 s")
    if h.fail_policy not in ("hold", "zero"):
        e.append("hil.fail_policy must be hold or zero")
    if h.fifo_priority is not None and not 1 <= h.fifo_priority <= 99:
        e.append("hil.fifo_priority must be 1-99")
    if h.watchdog_s is not None and h.watchdog_s <= 0:
        e.append("hil.watchdog_s must be > 0")
    if h.enabled and h.backend == "udp" and h.host in ("", "0.0.0.0"):
        e.append("hil.host must be the gateway address when backend = udp")
    if p.backend not in ("process", "thread", "serial") or p.workers < 0 or p.chunk < 0:
        e.append("parallel: backend process|thread|serial, workers >= 0, chunk >= 0")
    if not 0 <= l.grid_ef_kg_per_kwh_in <= 1.3 or not 0 <= l.renewable_ef_kg_per_kwh <= 1.3:
        e.append("ledger emission factors must be within 0-1.3 kg/kWh")
    if not 0 < l.conservative_factor <= 1.0:
        e.append("ledger.conservative_factor must be in (0, 1]")
    if a.auth not in ("strict", "open") or not 1 <= a.port <= 65535 or a.token_ttl_s < 60:
        e.append("api: auth strict|open, port 1-65535, token_ttl_s >= 60")
    if a.auth == "open" and a.host not in ("127.0.0.1", "localhost"):
        e.append("api.auth = open is only allowed on 127.0.0.1")
    return e


def load_config(path: str | None = None, env: dict | None = None) -> Config:
    env = os.environ if env is None else env
    raw = {}
    if path:
        with open(path, "rb") as source:
            raw = tomllib.load(source)
    cfg = Config()
    problems = []
    for f in fields(Config):
        if f.name == "operation_mode":
            mode = env.get("GRIDOS_OPERATION_MODE", raw.get(f.name, DEFAULT_OPERATION_MODE))
            try:
                cfg = replace(cfg, operation_mode=validate_operation_mode(mode))
            except ConfigError as exc:
                problems.append(str(exc))
            continue
        sec = getattr(cfg, f.name)
        vals = dict(raw.get(f.name, {}))
        unknown = set(vals) - {x.name for x in fields(sec)}
        if unknown:
            problems.append(f"unknown keys in [{f.name}]: {sorted(unknown)}")
        for x in fields(sec):
            ek = f"GRIDOS__{f.name.upper()}__{x.name.upper()}"
            if ek in env:
                try:
                    vals[x.name] = _coerce(getattr(sec, x.name), env[ek])
                except ValueError:
                    problems.append(f"{ek}={env[ek]!r} is not valid")
        try:
            cfg = replace(cfg, **{f.name: replace(sec, **{k: v for k, v in vals.items() if k in {x.name for x in fields(sec)}})})
        except TypeError as e:
            problems.append(str(e))
    problems += _validate(cfg)
    for sec_name in raw:
        if sec_name not in {f.name for f in fields(Config)}:
            problems.append(f"unknown section [{sec_name}]")
    if problems:
        raise ConfigError("; ".join(problems))
    return cfg


def deployment_operation_mode() -> OperationMode:
    path = os.environ.get("GRIDOS_CONFIG")
    if path:
        return load_config(path).operation_mode
    return validate_operation_mode(os.environ.get("GRIDOS_OPERATION_MODE", DEFAULT_OPERATION_MODE))


def trip_settings(cfg: Config):
    from gridos.l1_twin.ne39 import TripSettings
    t = TripSettings.for_system(cfg.system.freq_hz)
    return replace(t, f_over=cfg.system.f_over_hz or t.f_over, f_under=cfg.system.f_under_hz or t.f_under)


def build_driver(cfg: Config):
    """Instantiate the analog-output driver from [hil]: backend, profile, safety policy. File/UDP resources are opened here (call driver.close() on shutdown)."""
    from gridos.l1_twin.hil_channelmap import IOProfile, PROFILES
    from gridos.l1_twin.hil_driver import AnalogOutputDriver, FileBackend, LoopbackBackend, UdpBackend
    h = cfg.hil
    be = {"loopback": lambda: LoopbackBackend(), "udp": lambda: UdpBackend(h.host, h.port, operation_mode=cfg.operation_mode), "file": lambda: FileBackend(h.capture_path)}[h.backend]()
    pr = IOProfile(h.module, h.bits, h.v_range, 16, PROFILES[h.module].verified)
    return AnalogOutputDriver(be, pr, h.kv_ll, h.i_full_scale_ka, h.fail_policy, h.max_consecutive_errors, h.watchdog_s)
