"""Layer 5 / edge — prepaid smart-meter integration: balance engine, top-up tokens, safe disconnect policy.

What runs where: the balance engine runs ON the meter/edge node, so credit is deducted, warnings fire and the relay decision is taken with no link at all. Only events
(low credit, emergency credit, disconnect, reconnect, bypass suspicion) go upstream: ``uplink_bytes`` counts them next to what sending every interval would cost.
Money is Decimal and conserved exactly: sum(top-ups) - sum(charges) == balance (``ledger_balance_ok``).
Disconnect policy (a disconnect is a harm to a household, so it is slow, bounded and never silent):
  * low-credit warning at ``low_balance``; emergency credit down to ``-emergency_credit`` before any disconnect;
  * ``protected`` accounts (hospital, water works, medical-device households) are NEVER disconnected, the debt is recorded instead;
  * no disconnect during ``friendly_hours`` or while ``hold_disconnect`` is set (heat wave / cold snap declared by the operator): it is deferred, not forgotten;
  * a remote disconnect/reconnect order must pass the zero-trust command gate (signed, role, replay window); consumption while the relay is open raises a bypass alarm.
Tokens: ``make_token``/``redeem`` use HMAC-SHA256 over meter id, strictly increasing sequence and amount; replays, forgeries, wrong meters and over-limit amounts are refused.
These tokens are STS-LIKE. They are NOT IEC 62055-41 STS tokens: real STS needs the STS Association's key-management and a licensed vendor; this module shows the engine and the policy, not a certified token scheme.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum

from gridos.l5_intel.tariffs import CURRENCIES, TariffPlan, _q, daily_fixed_charge, marginal_price


class PState(str, Enum):
    ACTIVE = "ACTIVE"
    LOW_CREDIT = "LOW_CREDIT"
    EMERGENCY = "EMERGENCY_CREDIT"
    DISCONNECTED = "DISCONNECTED"


class PrepaidError(ValueError):
    pass


def make_token(key: bytes, meter_id: str, amount: Decimal, seq: int, currency: str) -> str:
    """Vendor side. Token = seq(6) + amount in minor units(10) + 16 hex of HMAC. Not an STS token (see module docstring)."""
    minor = int(Decimal(amount).scaleb(CURRENCIES[currency][1]))
    if minor <= 0 or minor >= 10 ** 10 or not (0 < seq < 10 ** 6):
        raise PrepaidError("amount or sequence out of range")
    mac = hmac.new(key, f"{meter_id}|{seq}|{minor}|{currency}".encode(), hashlib.sha256).hexdigest()[:16]
    return f"{seq:06d}{minor:010d}{mac}"


@dataclass
class PrepaidConfig:
    low_balance: Decimal = Decimal("50")
    emergency_credit: Decimal = Decimal("20")
    reconnect_min: Decimal = Decimal("1")
    max_topup: Decimal = Decimal("5000")
    protected: bool = False
    friendly_hours: tuple = tuple(list(range(20, 24)) + list(range(0, 8)))        # no disconnect between 20:00 and 08:00


@dataclass
class PrepaidMeter:
    meter_id: str
    plan: TariffPlan
    key: bytes
    cfg: PrepaidConfig = field(default_factory=PrepaidConfig)
    balance: Decimal = Decimal(0)
    state: PState = PState.ACTIVE
    hold_disconnect: bool = False
    last_seq: int = 0
    relay_open: bool = False
    events: list = field(default_factory=list)
    ledger: list = field(default_factory=list)                 # (ts, kind, amount, balance)
    _last_day: dt.date | None = None
    _flags: set = field(default_factory=set)

    def _ev(self, ts, code, **d):
        self.events.append((ts.isoformat(), code, d))

    def _rec(self, ts, kind, amount):
        self.ledger.append((ts, kind, amount, self.balance))

    # ---------------------------------------------------------------- consumption
    def consume(self, ts: dt.datetime, kwh: float) -> Decimal:
        """Deduct the cost of ``kwh`` consumed in the interval ending at ``ts``. Works offline. Returns the charge."""
        k = Decimal(str(kwh))
        if not k.is_finite() or k < 0:
            raise PrepaidError("energy must be a non-negative finite number")
        if self._last_day != ts.date():
            self._last_day = ts.date()
            fixed = _q(daily_fixed_charge(self.plan), self.plan.currency)
            if fixed:
                self.balance -= fixed; self._rec(ts, "fixed", -fixed)
        if self.relay_open and k > 0:
            self._ev(ts, "BYPASS_SUSPECTED", kwh=str(k))                      # energy flowed with the relay open: a bypass or a relay fault
        charge = _q(k * marginal_price(self.plan, ts), self.plan.currency) if not self.relay_open else Decimal(0)
        if charge:
            self.balance -= charge; self._rec(ts, "energy", -charge)
        self._update(ts)
        return charge

    # ---------------------------------------------------------------- top-up
    def redeem(self, ts: dt.datetime, token: str) -> Decimal:
        t = str(token).strip()
        if len(t) != 32 or not t[:16].isdigit():
            raise PrepaidError("malformed token")
        seq, minor, mac = int(t[:6]), int(t[6:16]), t[16:]
        ccy = self.plan.currency
        want = hmac.new(self.key, f"{self.meter_id}|{seq}|{minor}|{ccy}".encode(), hashlib.sha256).hexdigest()[:16]
        if not hmac.compare_digest(mac, want):
            self._ev(ts, "TOKEN_REFUSED", why="bad_mac_or_wrong_meter"); raise PrepaidError("token refused: not valid for this meter")
        if seq <= self.last_seq:
            self._ev(ts, "TOKEN_REFUSED", why="replay"); raise PrepaidError("token refused: already used or older than the last one")
        amount = Decimal(minor).scaleb(-CURRENCIES[ccy][1])
        if amount > self.cfg.max_topup:
            self._ev(ts, "TOKEN_REFUSED", why="over_limit"); raise PrepaidError("token refused: above the single top-up limit")
        self.last_seq = seq
        self.balance += amount; self._rec(ts, "topup", amount)
        self._update(ts)
        return amount

    # ---------------------------------------------------------------- policy
    def _friendly(self, ts) -> bool:
        return ts.hour in self.cfg.friendly_hours or self.hold_disconnect

    def _update(self, ts: dt.datetime) -> None:
        b, c = self.balance, self.cfg
        if self.relay_open:
            if b >= c.reconnect_min:
                self.relay_open = False; self._ev(ts, "RECONNECTED", balance=str(b))
            else:
                self.state = PState.DISCONNECTED; return
        if b > c.low_balance:
            self.state = PState.ACTIVE; self._flags.clear()
        elif b > 0:
            self.state = PState.LOW_CREDIT
            if "low" not in self._flags:
                self._flags.add("low"); self._ev(ts, "LOW_CREDIT", balance=str(b))
        elif b > -c.emergency_credit:
            self.state = PState.EMERGENCY
            if "emg" not in self._flags:
                self._flags.add("emg"); self._ev(ts, "EMERGENCY_CREDIT", balance=str(b))
        else:
            self.state = PState.EMERGENCY
            if c.protected:
                if "prot" not in self._flags:
                    self._flags.add("prot"); self._ev(ts, "PROTECTED_NO_DISCONNECT", debt=str(-b))
            elif self._friendly(ts):
                if "def" not in self._flags:
                    self._flags.add("def"); self._ev(ts, "DISCONNECT_DEFERRED", hour=ts.hour, hold=self.hold_disconnect)
            else:
                self._open(ts, "credit exhausted")

    def _open(self, ts, why):
        self.relay_open = True; self.state = PState.DISCONNECTED; self._flags.discard("def"); self._ev(ts, "DISCONNECTED", why=why, balance=str(self.balance))

    def tick(self, ts: dt.datetime) -> None:
        """Call at least hourly even with no consumption: a deferred disconnect fires when the friendly window ends."""
        self._update(ts)

    # ---------------------------------------------------------------- remote orders (through the zero-trust gate)
    def apply_command(self, ts: dt.datetime, envelope: dict, gate) -> dict:
        if not gate.authorise(envelope):
            return {"done": False, "reason": gate.log[-1]["why"]}
        kind = envelope["cmd"]["kind"]
        if kind == "METER_DISCONNECT":
            if self.cfg.protected:
                self._ev(ts, "ORDER_REFUSED", why="protected_account"); return {"done": False, "reason": "protected account: never disconnected"}
            if self._friendly(ts):
                self._ev(ts, "ORDER_REFUSED", why="friendly_hours_or_hold"); return {"done": False, "reason": "disconnect not allowed now (friendly hours / hold)"}
            self._open(ts, "operator order"); return {"done": True, "reason": "ok"}
        if kind == "METER_RECONNECT":
            if self.relay_open:
                self.relay_open = False; self._ev(ts, "RECONNECTED", why="operator order"); self._update(ts)
            return {"done": True, "reason": "ok"}
        return {"done": False, "reason": f"unknown meter command {kind}"}

    # ---------------------------------------------------------------- checks / reporting
    @property
    def ledger_balance_ok(self) -> bool:
        return sum((a for _, _, a, _ in self.ledger), Decimal(0)) == self.balance

    def uplink_bytes(self) -> int:
        return sum(len(json.dumps(e)) for e in self.events)
