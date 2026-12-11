"""Generate the SYNTHETIC example data set used by `gridos onboard` docs and tests (not real utility data)."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gridos.l1_twin import freq_aggregate as FA  # noqa: E402

out = os.path.join(os.path.dirname(__file__), "..", "configs", "onboarding", "example_country")
rng = np.random.default_rng(7)

# 1. frequency disturbance from a "true" system (H=4.2 s) with measurement noise
p = FA.AggregateParams(f0=50.0, s_mw=30000.0, h_s=4.2, headroom_mw=2500.0, damping_mw_per_hz=450.0)
t, f = FA.simulate(p, 1800.0, 30.0, 0.1)
with open(os.path.join(out, "freq_event.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t", "f"])
    for a, b in zip(t, f + rng.normal(0, 0.002, len(f))):
        w.writerow([f"{a:.2f}", f"{b:.4f}"])

# 2. 60 days hourly load with weather and a holiday
n = 24 * 60
h = np.arange(n)
base_day = 20_000 + 6000 * np.sin(2 * np.pi * (h % 24 - 9) / 24)
dow = (h // 24 + 4) % 7
temp = 28 + 6 * np.sin(2 * np.pi * (h % 24 - 14) / 24) + 2 * np.sin(h / 90.0)
hol_days = {10, 25}
load = base_day * np.where(dow >= 5, 0.88, 1.0) * np.where([(x // 24) in hol_days for x in h], 0.8, 1.0) + 220 * np.clip(temp - 30, 0, None) + rng.normal(0, 150, n)
with open(os.path.join(out, "load.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["ts_h", "load_mw", "temp_c"])
    for i in range(n):
        w.writerow([int(h[i]), f"{load[i]:.1f}", f"{temp[i]:.2f}"])

# 3. 40 meters x 14 days hourly, 3 of them tampered half-way
with open(os.path.join(out, "meters.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["meter_id", "kwh"])
    for m in range(40):
        base = rng.uniform(0.3, 1.5)
        for k in range(24 * 14):
            v = base * (1 + 0.5 * np.sin(2 * np.pi * (k % 24 - 19) / 24)) * rng.uniform(0.85, 1.15)
            if m in (5, 17, 33) and k > 24 * 7:
                v *= 0.08
            w.writerow([f"M{m:03d}", f"{v:.4f}"])

# 4. register capture for the tag map: 12 snapshots
with open(os.path.join(out, "registers.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["ts", "space", "address", "value"])
    for k in range(12):
        for sp, ad, v in (("holding", 0, 1000 + 5 * k), ("holding", 1, 0x0001), ("holding", 2, 0x4120), ("holding", 3, 0x0000), ("holding", 10, 0b1000 if k % 2 else 0), ("holding", 20, 5)):
            w.writerow([k, sp, ad, v])
print("written to", out)
