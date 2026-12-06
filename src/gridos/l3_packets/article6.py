"""Article 6.2 accounting for cross-border energy packets: ITMO ledger, corresponding adjustments (CA), BTR structured-summary rows.

What this is. Electricity crossing a border is not itself a mitigation outcome. A mitigation outcome (an ITMO) exists when an *activity* — e.g. a hydro plant in Nepal
displacing grid power in India — is authorised by the host country, its emission reduction is quantified with an approved methodology, and the units are first-transferred.
This module keeps that bookkeeping on top of delivered power packets:
  * `PacketReceipt`  — a delivered MWh block with source/sink country, interval and a hash chained to the previous receipt (tamper evidence; duplicates rejected)
  * `authorize`      — host-country authorisation of an activity (vintage range, quantity cap, authorised uses) — the Letter of Authorisation is an input, not generated
  * `issue`          — emission reduction = delivered MWh x displaced grid emission factor of the sink x conservativeness factor, capped by the authorisation; unique serials
  * `first_transfer` / `transfer` / `use_ndc` / `cancel` — state machine per serial block; a serial can be used once
  * corresponding adjustment — host country ADDS the first-transferred quantity to its emissions balance, the acquiring country SUBTRACTS what it uses (or, for a
    transfer, when it accepts); the sum over countries is conserved, which is the double-counting guarantee (`ca_balance_check`)
  * `btr_structured_summary(year)` — annual rows by cooperative approach and vintage (issued, first transferred, transferred, used, cancelled, held, CA applied), shaped like the
    UNFCCC agreed electronic format; the column names are this module's and MUST be checked against the template of the BTR year before submission.
  * `reconcile_with_tool_csv` — compares this ledger's host CAs with a CSV exported from the Gold Standard + Verra Article 6.2 reporting tool (20 Aug 2026, covers only credits
    registered under those two standards, for host-country 2026 BTRs). That tool has no public API: the export is a manual import, and ITMOs outside those registries are not in it.
Not here: authorisation workflow with a national focal point, registry-to-registry transfer, share of proceeds / OMGE, methodology approval, additionality, the first-transfer
vs. authorisation vs. use (A-F-U) event choices of countries that report on a 'use' basis. Emission factors below are PLACEHOLDERS (kind: synthetic) — replace with the host/acquirer's
official grid factor (e.g. CEA CO2 Baseline Database for India) before any real issuance.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field

# Grid emission factors in kg CO2/kWh (numerically identical to tCO2/MWh). IN = 0.71 (all-India average mix, the project's baseline parameter); renewable (solar/wind/hydro) project
# factor = 0.00. The other countries are placeholders, NOT official figures: replace them from the official source (`data_ingest.load_emission_factors`).
BASELINE_GRID_EF_KG_PER_KWH = 0.71
RENEWABLE_EF_KG_PER_KWH = 0.00
PLACEHOLDER_EF = {"IN": BASELINE_GRID_EF_KG_PER_KWH, "NP": 0.0, "BD": 0.60, "BT": 0.0, "DE": 0.38, "FR": 0.06, "AE": 0.42, "SA": 0.60, "KW": 0.65}


class Article6Error(Exception):
    pass


@dataclass(frozen=True)
class PacketReceipt:
    packet_id: str
    src: str                      # country code of the generating side
    dst: str                      # country code of the consuming side
    mwh: float
    interval: str                 # e.g. "2026-11-07T18:00Z/PT15M"
    activity: str                 # generating activity id (e.g. "NP-HYDRO-001")
    prev_hash: str = ""
    hash: str = ""

    @staticmethod
    def make(packet_id, src, dst, mwh, interval, activity, prev_hash="") -> "PacketReceipt":
        h = hashlib.sha256(json.dumps([packet_id, src, dst, round(mwh, 6), interval, activity, prev_hash]).encode()).hexdigest()
        return PacketReceipt(packet_id, src, dst, mwh, interval, activity, prev_hash, h)

    def valid(self) -> bool:
        return self.hash == hashlib.sha256(json.dumps([self.packet_id, self.src, self.dst, round(self.mwh, 6), self.interval, self.activity, self.prev_hash]).encode()).hexdigest()


@dataclass
class Authorization:
    activity: str
    host: str
    vintage_from: int
    vintage_to: int
    cap_tco2e: float
    uses: tuple = ("NDC",)
    acquirers: tuple | None = None            # None = any
    issued: float = 0.0
    project_ef_kg_per_kwh: float = RENEWABLE_EF_KG_PER_KWH         # emission factor of the generating activity (solar/wind/hydro = 0)


@dataclass
class Block:
    serial_from: int
    serial_to: int                            # inclusive; one serial = 1 tCO2e
    activity: str
    host: str
    vintage: int
    holder: str
    state: str = "issued"                     # issued | first_transferred | used | cancelled
    receipts: tuple = ()

    @property
    def qty(self) -> int:
        return self.serial_to - self.serial_from + 1


@dataclass
class ITMOLedger:
    ef: dict = field(default_factory=lambda: dict(PLACEHOLDER_EF))
    conservative_factor: float = 1.0
    receipts: dict = field(default_factory=dict)
    auth: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)
    entries: list = field(default_factory=list)       # (year, country, kind, qty, ref)  kind: CA_ADD | CA_SUB
    _next: int = 1
    _head: str = ""

    # --- packets -----------------------------------------------------------------------------------------------
    def receipt(self, packet_id, src, dst, mwh, interval, activity) -> PacketReceipt:
        if packet_id in self.receipts:
            raise Article6Error(f"duplicate packet {packet_id}")
        if mwh <= 0 or src == dst:
            raise Article6Error("a cross-border receipt needs mwh > 0 and src != dst")
        r = PacketReceipt.make(packet_id, src, dst, mwh, interval, activity, self._head)
        self._head = r.hash
        self.receipts[packet_id] = (r, False)               # (receipt, already used for issuance)
        return r

    def chain_ok(self) -> bool:
        prev = ""
        for r, _ in self.receipts.values():
            if r.prev_hash != prev or not r.valid():
                return False
            prev = r.hash
        return True

    # --- authorisation / issuance --------------------------------------------------------------------------------
    def authorize(self, a: Authorization) -> None:
        self.auth[a.activity] = a

    def issue(self, activity: str, packet_ids: list[str], vintage: int) -> Block:
        a = self.auth.get(activity)
        if a is None:
            raise Article6Error(f"activity {activity} is not authorised by a host country")
        if not a.vintage_from <= vintage <= a.vintage_to:
            raise Article6Error("vintage outside the authorisation")
        used = []
        for pid in packet_ids:
            r, spent = self.receipts[pid]
            if spent:
                raise Article6Error(f"packet {pid} already used for issuance")
            if r.activity != activity or r.src != a.host:
                raise Article6Error(f"packet {pid} does not belong to {activity}")
            used.append(pid)
        tco2 = sum(self.receipts[p][0].mwh * max(0.0, self.ef.get(self.receipts[p][0].dst, 0.0) - a.project_ef_kg_per_kwh) for p in used) * self.conservative_factor
        qty = int(tco2)                                      # whole tonnes only; the remainder stays unissued
        if a.issued + qty > a.cap_tco2e:
            raise Article6Error(f"issuance of {qty} tCO2e exceeds the authorised cap ({a.cap_tco2e - a.issued:.0f} left)")
        if qty <= 0:
            raise Article6Error("nothing to issue (displaced emission factor of the sink is zero or quantity < 1 t)")
        for p in used:
            self.receipts[p] = (self.receipts[p][0], True)
        b = Block(self._next, self._next + qty - 1, activity, a.host, vintage, holder=a.host, receipts=tuple(used))
        self._next += qty
        a.issued += qty
        self.blocks.append(b)
        return b

    # --- life cycle ------------------------------------------------------------------------------------------------
    def _split(self, b: Block, qty: int) -> Block:
        if qty <= 0 or qty > b.qty:
            raise Article6Error("bad quantity")
        if qty == b.qty:
            return b
        rest = Block(b.serial_from + qty, b.serial_to, b.activity, b.host, b.vintage, b.holder, b.state, b.receipts)
        b.serial_to = b.serial_from + qty - 1
        self.blocks.append(rest)
        return b

    def first_transfer(self, b: Block, to: str, qty: int | None = None, year: int = 2026) -> Block:
        a = self.auth[b.activity]
        if b.state != "issued" or b.holder != b.host:
            raise Article6Error("only issued units still held by the host can be first-transferred")
        if a.acquirers is not None and to not in a.acquirers:
            raise Article6Error(f"{to} is not an authorised acquirer")
        b = self._split(b, qty or b.qty)
        b.state, b.holder = "first_transferred", to
        self.entries.append((year, b.host, "CA_ADD", b.qty, f"{b.serial_from}-{b.serial_to}"))      # host adds the transferred quantity to its emissions balance
        return b

    def transfer(self, b: Block, to: str) -> Block:
        if b.state != "first_transferred":
            raise Article6Error("only first-transferred, unused units can be transferred on")
        b.holder = to
        return b

    def use_ndc(self, b: Block, year: int = 2030) -> Block:
        a = self.auth[b.activity]
        if b.state != "first_transferred":
            raise Article6Error("unit already used/cancelled or never first-transferred (no corresponding adjustment possible)")
        if "NDC" not in a.uses:
            raise Article6Error("NDC use is not authorised for this activity")
        b.state = "used"
        self.entries.append((year, b.holder, "CA_SUB", b.qty, f"{b.serial_from}-{b.serial_to}"))   # acquirer subtracts what it counts toward its NDC
        return b

    def cancel(self, b: Block) -> Block:
        if b.state not in ("issued", "first_transferred"):
            raise Article6Error("already used or cancelled")
        b.state = "cancelled"
        return b

    # --- checks and reports ---------------------------------------------------------------------------------------
    def ca_balance_check(self) -> dict:
        """No double counting: every used unit has exactly one host ADD and one acquirer SUB; a first-transferred unit has the ADD whether or not it is used yet.
        outstanding = first-transferred, unused quantity (host already adjusted, nobody has claimed it)."""
        add = sum(q for _, _, k, q, _ in self.entries if k == "CA_ADD")
        sub = sum(q for _, _, k, q, _ in self.entries if k == "CA_SUB")
        used = sum(b.qty for b in self.blocks if b.state == "used")
        ft = sum(b.qty for b in self.blocks if b.state in ("first_transferred", "used"))
        return {"ca_add": add, "ca_sub": sub, "used": used, "first_transferred": ft, "outstanding": add - sub, "consistent": add == ft and sub == used and add >= sub}

    def emissions_balance(self, country: str, year_max: int = 9999) -> int:
        """Net CA to the country's emissions balance up to year_max: + (host add) / - (acquirer subtract)."""
        return sum((q if k == "CA_ADD" else -q) for y, c, k, q, _ in self.entries if c == country and y <= year_max)

    def btr_structured_summary(self, year: int) -> list[dict]:
        rows = {}
        for b in self.blocks:
            key = (b.host, b.activity, b.vintage)
            r = rows.setdefault(key, {"host": b.host, "cooperative_approach": b.activity, "vintage": b.vintage, "metric": "tCO2e", "issued": 0, "first_transferred": 0, "used": 0,
                                      "cancelled": 0, "held_by_host": 0, "held_by_acquirers": 0, "first_transfers_by_acquirer": {}})
            r["issued"] += b.qty
            if b.state in ("first_transferred", "used"):
                r["first_transferred"] += b.qty
                r["first_transfers_by_acquirer"][b.holder] = r["first_transfers_by_acquirer"].get(b.holder, 0) + b.qty
            if b.state == "used":
                r["used"] += b.qty
            if b.state == "cancelled":
                r["cancelled"] += b.qty
            if b.state == "issued":
                r["held_by_host"] += b.qty
            if b.state == "first_transferred":
                r["held_by_acquirers"] += b.qty
        for r in rows.values():
            r["corresponding_adjustment_applied"] = sum(q for y, c, k, q, ref in self.entries if k == "CA_ADD" and c == r["host"] and y <= year and self._ref_in(ref, r))
            r["report_year"] = year
        return sorted(rows.values(), key=lambda r: (r["host"], r["cooperative_approach"], r["vintage"]))

    def _ref_in(self, ref: str, row: dict) -> bool:
        s, e = (int(x) for x in ref.split("-"))
        return any(b.serial_from <= s and e <= b.serial_to and b.activity == row["cooperative_approach"] and b.vintage == row["vintage"] for b in self.blocks)


def reconcile_with_tool_csv(ledger: ITMOLedger, path: str, country_col: str = "country", vintage_col: str = "vintage", ca_col: str = "ca_tco2e", year: int = 9999) -> dict:
    """Compare the host CAs of this ledger with a CSV exported from the Gold Standard + Verra tool. Differences are listed per (country, vintage); a ledger entry the tool
    does not know is expected if the activity is registered elsewhere, and a tool row this ledger does not know means GRID-OS has not seen that issuance."""
    tool = {}
    for r in csv.DictReader(open(path, newline="")):
        tool[(r[country_col], int(r[vintage_col]))] = tool.get((r[country_col], int(r[vintage_col])), 0.0) + float(r[ca_col])
    mine = {}
    for b in ledger.blocks:
        if b.state in ("first_transferred", "used"):
            mine[(b.host, b.vintage)] = mine.get((b.host, b.vintage), 0.0) + b.qty
    keys = sorted(set(tool) | set(mine))
    diff = [{"country": c, "vintage": v, "ledger": mine.get((c, v), 0.0), "tool": tool.get((c, v), 0.0), "delta": mine.get((c, v), 0.0) - tool.get((c, v), 0.0)} for c, v in keys]
    return {"matched": all(abs(d["delta"]) < 1e-9 for d in diff), "differences": [d for d in diff if abs(d["delta"]) >= 1e-9], "rows": len(diff)}


# ---- reconciliation export: CSV / JSON with a hash chain and a record fingerprint -------------------------------------------------------------------------------------------
RECON_HEADERS = ["row_id", "serial_from", "serial_to", "quantity_tco2e", "activity_id", "host_country", "vintage", "state", "holder", "first_transfer_year", "use_year",
                 "grid_ef_kg_per_kwh", "project_ef_kg_per_kwh", "energy_mwh", "receipt_ids", "fingerprint", "prev_hash", "row_hash"]
FINGERPRINT_FIELDS = ["serial_from", "serial_to", "quantity_tco2e", "activity_id", "host_country", "vintage"]       # what must agree 1-to-1 with a registry record, independent of the chain


def fingerprint(rec: dict, fields=FINGERPRINT_FIELDS) -> str:
    """Order-independent record identity: sha256 over the normalised identity fields (ints as ints, text stripped/upper-cased)."""
    norm = [(f, int(rec[f]) if f in ("serial_from", "serial_to", "quantity_tco2e", "vintage") else str(rec[f]).strip().upper()) for f in fields]
    return hashlib.sha256(json.dumps(norm).encode()).hexdigest()


def ledger_records(ledger: ITMOLedger) -> list[dict]:
    years = {}
    for y, c, k, q, ref in ledger.entries:
        years.setdefault(ref, {})[k] = y
    rows = []
    for i, b in enumerate(sorted(ledger.blocks, key=lambda x: x.serial_from)):
        ref = f"{b.serial_from}-{b.serial_to}"
        mwh = sum(ledger.receipts[p][0].mwh for p in b.receipts)
        dst = {ledger.receipts[p][0].dst for p in b.receipts}
        grid_ef = max((ledger.ef.get(d, 0.0) for d in dst), default=0.0)
        rec = {"row_id": i + 1, "serial_from": b.serial_from, "serial_to": b.serial_to, "quantity_tco2e": b.qty, "activity_id": b.activity, "host_country": b.host, "vintage": b.vintage,
               "state": b.state, "holder": b.holder, "first_transfer_year": years.get(ref, {}).get("CA_ADD", ""), "use_year": years.get(ref, {}).get("CA_SUB", ""),
               "grid_ef_kg_per_kwh": grid_ef, "project_ef_kg_per_kwh": ledger.auth[b.activity].project_ef_kg_per_kwh, "energy_mwh": round(mwh, 6), "receipt_ids": "|".join(b.receipts)}
        rec["fingerprint"] = fingerprint(rec)
        rows.append(rec)
    prev = ""
    for rec in rows:                                                                    # hash chain over every other column: a changed or removed row breaks all later hashes
        rec["prev_hash"] = prev
        body = json.dumps([rec[h] for h in RECON_HEADERS if h != "row_hash"], default=str)
        rec["row_hash"] = hashlib.sha256(body.encode()).hexdigest()
        prev = rec["row_hash"]
    return rows


def export_reconciliation_csv(ledger: ITMOLedger, path: str, header_map: dict | None = None) -> dict:
    """Write the standard reconciliation CSV. `header_map` renames columns to a registry's headers ({ours: theirs}); the chain is computed on the standard names first."""
    rows = ledger_records(ledger)
    hm = header_map or {}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([hm.get(h, h) for h in RECON_HEADERS])
        for r in rows:
            w.writerow([r[h] for h in RECON_HEADERS])
    return {"rows": len(rows), "head_hash": rows[-1]["row_hash"] if rows else "", "path": path}


def export_reconciliation_json(ledger: ITMOLedger, path: str | None = None) -> str:
    out = json.dumps({"schema": RECON_HEADERS, "fingerprint_fields": FINGERPRINT_FIELDS, "records": ledger_records(ledger)}, indent=1, default=str)
    if path:
        open(path, "w").write(out)
    return out


def verify_reconciliation_csv(path: str, header_map: dict | None = None) -> dict:
    """Recompute fingerprints and the chain of an exported CSV: detects an edited, reordered, inserted or deleted row."""
    inv = {v: k for k, v in (header_map or {}).items()}
    rows = [{inv.get(k, k): v for k, v in r.items()} for r in csv.DictReader(open(path, newline=""))]
    prev, bad = "", []
    for i, r in enumerate(rows):
        fp = fingerprint(r)
        # numeric columns come back from the CSV as text: restore their types before re-hashing
        body_text = json.dumps([_typed(h, r[h]) for h in RECON_HEADERS if h != "row_hash"], default=str)
        ok = r["prev_hash"] == prev and r["fingerprint"] == fp and hashlib.sha256(body_text.encode()).hexdigest() == r["row_hash"]
        if not ok:
            bad.append(i + 1)
        prev = r["row_hash"]
    return {"rows": len(rows), "ok": not bad, "bad_rows": bad, "head_hash": prev}


def _typed(h: str, v: str):
    if h in ("row_id", "serial_from", "serial_to", "quantity_tco2e", "vintage"):
        return int(v)
    if h in ("first_transfer_year", "use_year"):
        return int(v) if v != "" else ""
    if h in ("grid_ef_kg_per_kwh", "project_ef_kg_per_kwh", "energy_mwh"):
        return float(v)
    return v


def match_registry_csv(ledger: ITMOLedger, registry_csv: str, header_map: dict | None = None) -> dict:
    """1-to-1 matching of ledger records against a registry export by fingerprint. `header_map` is {our name: registry header}. Returns matched / only-in-ledger / only-in-registry."""
    inv = {v: k for k, v in (header_map or {}).items()}
    theirs = {}
    for r in csv.DictReader(open(registry_csv, newline="")):
        rec = {inv.get(k, k): v for k, v in r.items()}
        theirs[fingerprint(rec)] = rec
    mine = {r["fingerprint"]: r for r in ledger_records(ledger)}
    return {"matched": sorted(set(mine) & set(theirs)).__len__(), "only_in_ledger": [mine[k]["row_id"] for k in mine if k not in theirs], "only_in_registry": [theirs[k] for k in theirs if k not in mine],
            "one_to_one": set(mine) == set(theirs) and len(mine) == len(theirs)}


# ---- persistence ------------------------------------------------------------------------------------------------------------------------------------------------------------
def ledger_to_dict(L: ITMOLedger) -> dict:
    return {"version": 1, "ef": L.ef, "conservative_factor": L.conservative_factor, "next": L._next, "head": L._head,
            "receipts": [{**{k: getattr(r, k) for k in ("packet_id", "src", "dst", "mwh", "interval", "activity", "prev_hash", "hash")}, "spent": spent} for r, spent in L.receipts.values()],
            "auth": [{"activity": a.activity, "host": a.host, "vintage_from": a.vintage_from, "vintage_to": a.vintage_to, "cap_tco2e": a.cap_tco2e, "uses": list(a.uses),
                      "acquirers": None if a.acquirers is None else list(a.acquirers), "issued": a.issued, "project_ef_kg_per_kwh": a.project_ef_kg_per_kwh} for a in L.auth.values()],
            "blocks": [{"serial_from": b.serial_from, "serial_to": b.serial_to, "activity": b.activity, "host": b.host, "vintage": b.vintage, "holder": b.holder, "state": b.state,
                        "receipts": list(b.receipts)} for b in L.blocks],
            "entries": [list(e) for e in L.entries]}


def ledger_from_dict(d: dict) -> ITMOLedger:
    L = ITMOLedger(ef=dict(d["ef"]), conservative_factor=d["conservative_factor"])
    L._next, L._head = d["next"], d["head"]
    for r in d["receipts"]:
        L.receipts[r["packet_id"]] = (PacketReceipt(r["packet_id"], r["src"], r["dst"], r["mwh"], r["interval"], r["activity"], r["prev_hash"], r["hash"]), r["spent"])
    for a in d["auth"]:
        L.auth[a["activity"]] = Authorization(a["activity"], a["host"], a["vintage_from"], a["vintage_to"], a["cap_tco2e"], tuple(a["uses"]),
                                              None if a["acquirers"] is None else tuple(a["acquirers"]), a["issued"], a["project_ef_kg_per_kwh"])
    for b in d["blocks"]:
        L.blocks.append(Block(b["serial_from"], b["serial_to"], b["activity"], b["host"], b["vintage"], b["holder"], b["state"], tuple(b["receipts"])))
    L.entries = [tuple(e) for e in d["entries"]]
    return L


def block_at(L: ITMOLedger, serial_from: int) -> Block:
    for b in L.blocks:
        if b.serial_from == serial_from:
            return b
    raise Article6Error(f"no block starts at serial {serial_from}")
