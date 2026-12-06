"""Second version of the 8-act demo script (sixth round + this round): the themes requested for Acts 2, 3, 5, 6, 7 and 8.

Act 2 adds renewable intermittency to the communications act; Act 3 adds load forecasting and predictive dispatch; Act 5 becomes microgrid islanding; Act 6
becomes resynchronisation with a phase-locked loop; Act 7 adds peer-to-peer trading; Act 8 becomes a cyber event (false data injection). Every number on screen
comes from a simulation in this repository (``video_v2.build_data``); the narration says what each plot does NOT show. The original script (``acts.ACT_SCRIPT``) and the dashboard panels
that depend on it are unchanged."""
ACT_SCRIPT_V2 = [
    {"id": 1, "start": 0, "end": 12, "panel": "p_ops", "feature": "Operations overview",
     "title": "Act 1 · Normal state",
     "narration": "Three aggregate areas, 15 buses, four tie lines. Frequency 50 Hz, every line well below its limit."},
    {"id": 2, "start": 12, "end": 24, "panel": "p_cosim", "feature": "Renewable intermittency + communications failure",
     "title": "Act 2 · Renewable intermittency and a degraded network",
     "narration": "Left: solar and wind swing, and a sandstorm takes solar down ~90 % over 30 s; battery storage rate-limits what the grid sees. Right: with 30 % packet loss every exchange step still lands exactly once, in order. A sandstorm front takes seconds to minutes, not milliseconds; the storage and the reserve decide the outcome."},
    {"id": 3, "start": 24, "end": 36, "panel": "p_cascade", "feature": "Load forecasting, predictive dispatch and cascade start",
     "title": "Act 3 · Forecast sees the peak; without automation the cascade follows",
     "narration": "Right: a gradient-boosted forecast trained on history predicts tomorrow's peak and the hour it crosses the loading threshold, hours ahead. Left: the cascade if nothing acts — Line A fails, Line B passes 125 % and its breaker timer starts. The forecast gives hours of lead for dispatch; the breaker timer is 0.5 s."},
    {"id": 4, "start": 36, "end": 48, "panel": "p_guard", "feature": "GRID-OS automation — step 3",
     "title": "Act 4 · GRID-OS stops the cascade at step 3",
     "narration": "Same fault, same loads. Step 3: the edge guard sheds the minimum priority-ordered load (or re-dispatches HVDC) inside the breaker delay. No trip, no blackout."},
    {"id": 5, "start": 48, "end": 60, "panel": "p_vh", "feature": "Microgrid islanding",
     "title": "Act 5 · Microgrid islanding",
     "narration": "The main grid sags. A sub-zone opens its tie and runs on its battery and local generation. Planned (battery takes the import first): seamless. Unplanned (tie opens on a fault): frequency dips and under-frequency shedding holds the island. Without storage the island collapses."},
    {"id": 6, "start": 60, "end": 72, "panel": "p_hvdc", "feature": "Resynchronisation and grid re-connection",
     "title": "Act 6 · Resynchronisation and re-connection",
     "narration": "The island's frequency and phase are steered onto the main grid's. A sync-check releases the breaker only when voltage, slip and the predicted angle at the closing instant are inside the window; a PLL tracks the grid angle. Closing at the wrong angle would be an inrush, shown for comparison."},
    {"id": 7, "start": 72, "end": 84, "panel": "p_prot", "feature": "Peer-to-peer energy trading",
     "title": "Act 7 · Peer-to-peer energy trading",
     "narration": "Microgrid units with surplus sell to units with a deficit, within the links' capacity and the buyers' limit prices; every trade is a log entry with energy tokens and a payment. Energy and money balance; the unit whose limit price is too low stays unmet."},
    {"id": 8, "start": 84, "end": 96, "panel": "p_replay", "feature": "Cyber event: false data injection",
     "title": "Act 8 · Cyber event — false data injection",
     "narration": "Falsified measurements: gross ones are flagged and removed by the bad-data test; a stealthy one passes it and is caught only by an independent PMU cross-check. A biased frequency sensor makes AGC move the real frequency; a median vote over redundant sensors restores it. The result is measured, not scripted."},
]


def scaled_v2(seconds: float) -> list[dict]:
    k = seconds / 96.0
    return [dict(a, start=a["start"] * k, end=a["end"] * k) for a in ACT_SCRIPT_V2]
