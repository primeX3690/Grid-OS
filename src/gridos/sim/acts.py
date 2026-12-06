"""Single source of truth for the 8-act demo: the video renderer and the dashboard both read this list.

Each act maps to exactly one dashboard panel (element id), so what the viewer sees in the video is the panel that lights up
in the dashboard's Demo mode at the same moment."""
ACT_SCRIPT = [
    {"id": 1, "start": 0, "end": 15, "panel": "p_ops", "feature": "Operations overview",
     "title": "Act 1 · Normal state",
     "narration": "Three aggregate areas, 15 buses, four tie lines. Frequency 50 Hz, every line well below its limit."},
    {"id": 2, "start": 15, "end": 30, "panel": "p_cosim", "feature": "Co-simulation exchange, ns-3 and comms failure",
     "title": "Act 2 · Communications failure — built-in link model and real ns-3",
     "narration": "30 % loss, duplicates, reordering and corruption — and a real ns-3 link at 30 % loss: every 0.5 s step still lands exactly once, in order. If the control path dies, the edge guard keeps working."},
    {"id": 3, "start": 30, "end": 45, "panel": "p_cascade", "feature": "Cascade start (no automation)",
     "title": "Act 3 · Cascade starts",
     "narration": "Step 1: Line A fails. Step 2: its flow lands on Line B, which passes 125 % and starts the 0.5 s breaker timer. Without automation Line B trips and the north zone blacks out."},
    {"id": 4, "start": 45, "end": 60, "panel": "p_guard", "feature": "GRID-OS automation — step 3",
     "title": "Act 4 · GRID-OS stops the cascade at step 3",
     "narration": "Same fault, same loads. Step 3: the edge guard sheds the minimum priority-ordered load (or re-dispatches HVDC) inside the breaker delay. No trip, no blackout."},
    {"id": 5, "start": 60, "end": 75, "panel": "p_vh", "feature": "Voltage control and excitation-limiter timing",
     "title": "Act 5 · Voltage control and the over-excitation limiter",
     "narration": "Heavy load without control sinks voltage toward collapse; tap changers and shunts hold it. The inverse-time excitation limiter holds voltage up for ~10 s, then runs back — and the dip that follows is visible."},
    {"id": 6, "start": 75, "end": 90, "panel": "p_hvdc", "feature": "HVDC support and DC-line transients",
     "title": "Act 6 · HVDC support and DC-line transients",
     "narration": "Frequency support and emergency power relieve a weak area. The DC side has real dynamics: AC-voltage dips, a pole-to-pole fault with blocking and restart — and a fault during the dip makes the weak area's nadir worse."},
    {"id": 7, "start": 90, "end": 105, "panel": "p_prot", "feature": "Generator protection coordination",
     "title": "Act 7 · Generator protection and load-shedding coordination",
     "narration": "After losing a large unit, the under-frequency load-shedding ladder acts first and the island survives. Without it, the remaining machines trip on under-frequency one after another."},
    {"id": 8, "start": 105, "end": 120, "panel": "p_replay", "feature": "Stabilized — your datasets",
     "title": "Act 8 · Stabilized — your two datasets",
     "narration": "The simulated timeline passes through the same operator statuses as your CSV. On your capacity/limit data the lines never overload — reserve does: GRID-OS restores N-1 security before the unit is lost."},
]


def scaled(seconds: float) -> list[dict]:
    k = seconds / 120.0
    return [dict(a, start=a["start"] * k, end=a["end"] * k) for a in ACT_SCRIPT]
