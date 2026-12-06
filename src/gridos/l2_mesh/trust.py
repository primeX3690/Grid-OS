"""Layer 2 — Byzantine-robust plausibility & reputation (physics-aware)."""
from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field

# absolute floors so a tight honest cluster does not make tiny noise look hostile
FLOORS = {"f": 0.05, "p": 2.0, "soc": 0.03}


@dataclass
class TrustManager:
    z_max: float = 6.0
    min_reporters: int = 3
    strike_penalty: float = 0.30
    invalid_penalty: float = 0.60
    recovery: float = 0.03
    quarantine_below: float = 0.25
    score: dict = field(default_factory=lambda: defaultdict(lambda: 1.0))
    _latest: dict = field(default_factory=lambda: defaultdict(dict))

    def observe(self, issuer: str, key: str, value: float) -> None:
        self._latest[key][issuer] = value

    def report_invalid(self, issuer: str) -> bool:
        self.score[issuer] -= self.invalid_penalty
        return self.score[issuer] <= self.quarantine_below

    def evaluate(self) -> list[str]:
        """Compare each reporter with the robust median of its peers; return newly condemned issuers."""
        condemned = []
        for key, reports in self._latest.items():
            if len(reports) < self.min_reporters:
                continue
            vals = list(reports.values())
            med = statistics.median(vals)
            mad = statistics.median(abs(v - med) for v in vals) * 1.4826
            floor = FLOORS.get(key.split(":")[0], 1e-3)
            scale = max(mad, floor)
            for issuer, v in reports.items():
                if abs(v - med) / scale > self.z_max:
                    self.score[issuer] -= self.strike_penalty
                else:
                    self.score[issuer] = min(1.0, self.score[issuer] + self.recovery)
                if self.score[issuer] <= self.quarantine_below and issuer not in condemned:
                    condemned.append(issuer)
            reports.clear()
        return condemned
