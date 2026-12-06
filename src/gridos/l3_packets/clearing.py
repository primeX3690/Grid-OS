"""Layer 1/3 — clearing and settlement micro-fee framework (cross-border).

``FxTable``      directed exchange rates with a validity time; cross rates are derived by composing known
                 rates.  Only published *pegs* are built in (NPR 1.6 per INR; AED 3.6725 and SAR 3.75 per USD);
                 every floating rate (USD/INR, BDT/USD, ...) must be supplied by the operator's treasury —
                 there is no default, and a missing path raises instead of guessing.
``ClearingNode`` settles a delivered packet: energy value in the seller's currency, converted to the buyer's
                 currency, plus a *micro-fee* on the transmission (default 0.0001 % of the settled value, with an
                 optional fixed fee per packet and a floor).  All amounts are Decimal in minor units (no float drift);
                 postings are appended to a hash-chained journal; per currency, all postings sum to zero.

This module is the accounting and fee logic.  Moving real money needs an authorised payment channel and a legal
settlement agreement between the parties; none is implied or connected here.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal, getcontext
from typing import Callable

getcontext().prec = 40

MINOR = {"INR": 2, "NPR": 2, "BDT": 2, "AED": 2, "SAR": 2, "USD": 2, "EUR": 2, "BTN": 2, "LKR": 2, "OMR": 3}
PEGS = {("INR", "NPR"): Decimal("1.6"), ("USD", "AED"): Decimal("3.6725"), ("USD", "SAR"): Decimal("3.75")}


class ClearingError(Exception):
    pass


def _q(x: Decimal, ccy: str) -> Decimal:
    d = MINOR.get(ccy, 2)
    return x.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_EVEN)


@dataclass
class FxTable:
    rates: dict = field(default_factory=dict)       # (from, to) -> (rate, valid_from_s)

    def __post_init__(self) -> None:
        for (a, b), r in PEGS.items():
            self.rates[(a, b)] = (r, 0.0)

    @classmethod
    def from_snapshot(cls, path: str) -> "FxTable":
        """Load a snapshot CSV (columns pair 'AAA/BBB' = BBB per 1 AAA, rate, as_of, basis, source, note).  Rows are indicative
        mid-market quotes or pegs, never dealing rates; ``as_of`` is kept on the table (``as_of``) so stale snapshots are visible."""
        import csv
        fx = cls()
        fx.as_of = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                a, b = row["pair"].split("/")
                fx.set(a, b, row["rate"], 0.0)
                fx.as_of[(a, b)] = row["as_of"]
        return fx

    def set(self, a: str, b: str, rate, t: float = 0.0) -> None:
        self.rates[(a, b)] = (Decimal(str(rate)), t)

    def _direct(self, a: str, b: str) -> Decimal | None:
        if a == b:
            return Decimal(1)
        if (a, b) in self.rates:
            return self.rates[(a, b)][0]
        if (b, a) in self.rates:
            return Decimal(1) / self.rates[(b, a)][0]
        return None

    def rate(self, a: str, b: str) -> Decimal:
        r = self._direct(a, b)
        if r is not None:
            return r
        ccys = {c for k in self.rates for c in k}
        for m in ccys:                                   # one intermediate currency
            r1, r2 = self._direct(a, m), self._direct(m, b)
            if r1 is not None and r2 is not None:
                return r1 * r2
        raise ClearingError(f"no exchange rate path {a}->{b}; supply it in FxTable")


@dataclass
class Posting:
    account: str
    currency: str
    amount: Decimal


@dataclass
class JournalEntry:
    seq: int
    packet_id: str
    postings: list
    meta: dict
    prev: str
    h: str = ""


@dataclass
class FeeSchedule:
    rate: Decimal = Decimal("0.000001")             # 0.0001 %
    fixed: Decimal = Decimal(0)                     # per packet, in the fee currency
    floor: Decimal = Decimal(0)
    currency: str = "INR"
    account: str = "operator:fees"


class ClearingNode:
    def __init__(self, fx: FxTable, fee: FeeSchedule | None = None, name: str = "clearing",
                 revenue_hook: Callable[[dict], None] | None = None):
        self.fx, self.fee, self.name, self.hook = fx, fee or FeeSchedule(), name, revenue_hook
        self.journal: list[JournalEntry] = []
        self.balances: dict[tuple, Decimal] = defaultdict(Decimal)
        self._seen: set = set()

    def settle(self, packet_id: str, seller: tuple, buyer: tuple, delivered_mwh, price_per_mwh, t: float = 0.0) -> JournalEntry:
        """seller/buyer = (account, currency).  price_per_mwh is in the seller's currency.  Settles a packet id once."""
        if packet_id in self._seen:
            raise ClearingError(f"packet {packet_id} already settled")
        (s_acc, s_ccy), (b_acc, b_ccy) = seller, buyer
        mwh = Decimal(str(delivered_mwh))
        if mwh < 0:
            raise ClearingError("negative delivery")
        value_s = _q(mwh * Decimal(str(price_per_mwh)), s_ccy)
        fx = self.fx.rate(s_ccy, b_ccy)
        value_b = _q(value_s * fx, b_ccy)
        # fee: charged to the buyer on the settled value, expressed in the fee currency, collected in buyer currency
        fee_cur = self.fee.currency
        value_fee = value_s * self.fx.rate(s_ccy, fee_cur)
        fee_in_fee_ccy = max(value_fee * self.fee.rate + self.fee.fixed, self.fee.floor) if value_s > 0 else Decimal(0)
        fee_in_fee_ccy = _q(fee_in_fee_ccy, fee_cur)
        fee_b = _q(fee_in_fee_ccy * self.fx.rate(fee_cur, b_ccy), b_ccy)
        pos = f"{self.name}:position"
        raw = [(b_acc, b_ccy, -(value_b + fee_b)),          # buyer pays energy + fee in its own currency
               (pos, b_ccy, value_b),                       # clearing position receives the energy payment
               (self.fee.account, b_ccy, fee_b),            # operator receives the fee
               (s_acc, s_ccy, value_s),                     # seller is paid in its own currency
               (pos, s_ccy, -value_s)]                      # clearing pays it out of its position in that currency
        agg: dict[tuple, Decimal] = defaultdict(Decimal)
        for acc, ccy, amt in raw:
            agg[(acc, ccy)] += amt
        postings = [Posting(a, c, v) for (a, c), v in agg.items()]
        prev = self.journal[-1].h if self.journal else "0" * 64
        e = JournalEntry(len(self.journal) + 1, packet_id, postings,
                         {"t": t, "mwh": str(mwh), "price": str(price_per_mwh), "fx": str(fx), "value_seller": str(value_s),
                          "value_buyer": str(value_b), "fee": str(fee_b), "fee_ccy": b_ccy}, prev)
        e.h = self._hash(e)
        self.journal.append(e)
        for p in e.postings:
            self.balances[(p.account, p.currency)] += p.amount
        self._seen.add(packet_id)
        if self.hook:
            self.hook({"packet_id": packet_id, "fee": fee_b, "currency": b_ccy, "t": t})
        return e

    @staticmethod
    def _hash(e: JournalEntry) -> str:
        body = json.dumps([e.seq, e.packet_id, [(p.account, p.currency, str(p.amount)) for p in e.postings], e.meta, e.prev],
                          sort_keys=True, separators=(",", ":"))
        return hashlib.sha3_256(body.encode()).hexdigest()

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for e in self.journal:
            if e.prev != prev or e.h != self._hash(e):
                return False
            prev = e.h
        return True

    def zero_sum(self) -> dict:
        """Per currency, the sum of all balances (must be exactly zero)."""
        tot: dict[str, Decimal] = defaultdict(Decimal)
        for (a, c), v in self.balances.items():
            tot[c] += v
        return dict(tot)

    def fees_collected(self) -> dict:
        out: dict[str, Decimal] = defaultdict(Decimal)
        for (a, c), v in self.balances.items():
            if a == self.fee.account:
                out[c] += v
        return dict(out)


def settlement_instructions_csv(node: "ClearingNode", path: str, creditor_ref: dict | None = None) -> int:
    """Write one payment instruction per journal entry (debtor, creditor, currency, amount, value date, end-to-end id = packet id)
    for the operator's bank / clearing agent to load.  It is a plain CSV hand-off, not a bank message format, and moves no money."""
    import csv
    refs = creditor_ref or {}
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["end_to_end_id", "seq", "debtor", "debtor_ccy", "debtor_amount", "creditor", "creditor_ccy", "creditor_amount",
                    "fee_account", "fee_ccy", "fee_amount", "fx_rate", "journal_hash"])
        for e in node.journal:
            pos = {(p.account, p.currency): p.amount for p in e.postings}
            deb = next(((a, c, -v) for (a, c), v in pos.items() if v < 0 and not a.endswith(":position")), None)
            cre = next(((a, c, v) for (a, c), v in pos.items() if v > 0 and not a.endswith(":position") and a != node.fee.account), None)
            fee = pos.get((node.fee.account, e.meta["fee_ccy"]), Decimal(0))
            if deb is None or cre is None:
                continue
            w.writerow([e.packet_id, e.seq, refs.get(deb[0], deb[0]), deb[1], str(deb[2]), refs.get(cre[0], cre[0]), cre[1], str(cre[2]),
                        node.fee.account, e.meta["fee_ccy"], str(fee), e.meta["fx"], e.h])
            n += 1
    return n
