# 8-act video ↔ dashboard script
Generated from `gridos/sim/acts.py`. In the dashboard, Demo mode lights the matching panel (and follows the video's clock when `outputs/gridos_demo.mp4` exists).

| Act | Time | Dashboard panel (element id) | What the viewer sees |
|---|---|---|---|
| 1 · Normal state | 0–15 s | Operations overview (`p_ops`) | Three aggregate areas, 15 buses, four tie lines. Frequency 50 Hz, every line well below its limit. |
| 2 · Communications failure — built-in link model and real ns-3 | 15–30 s | Co-simulation exchange, ns-3 and comms failure (`p_cosim`) | 30 % loss, duplicates, reordering and corruption — and a real ns-3 link at 30 % loss: every 0.5 s step still lands exactly once, in order. If the control path dies, the edge guard keeps working. |
| 3 · Cascade starts | 30–45 s | Cascade start (no automation) (`p_cascade`) | Step 1: Line A fails. Step 2: its flow lands on Line B, which passes 125 % and starts the 0.5 s breaker timer. Without automation Line B trips and the north zone blacks out. |
| 4 · GRID-OS stops the cascade at step 3 | 45–60 s | GRID-OS automation — step 3 (`p_guard`) | Same fault, same loads. Step 3: the edge guard sheds the minimum priority-ordered load (or re-dispatches HVDC) inside the breaker delay. No trip, no blackout. |
| 5 · Voltage control and the over-excitation limiter | 60–75 s | Voltage control and excitation-limiter timing (`p_vh`) | Heavy load without control sinks voltage toward collapse; tap changers and shunts hold it. The inverse-time excitation limiter holds voltage up for ~10 s, then runs back — and the dip that follows is visible. |
| 6 · HVDC support and DC-line transients | 75–90 s | HVDC support and DC-line transients (`p_hvdc`) | Frequency support and emergency power relieve a weak area. The DC side has real dynamics: AC-voltage dips, a pole-to-pole fault with blocking and restart — and a fault during the dip makes the weak area's nadir worse. |
| 7 · Generator protection and load-shedding coordination | 90–105 s | Generator protection coordination (`p_prot`) | After losing a large unit, the under-frequency load-shedding ladder acts first and the island survives. Without it, the remaining machines trip on under-frequency one after another. |
| 8 · Stabilized — your two datasets | 105–120 s | Stabilized — your datasets (`p_replay`) | The simulated timeline passes through the same operator statuses as your CSV. On your capacity/limit data the lines never overload — reserve does: GRID-OS restores N-1 security before the unit is lost. |
