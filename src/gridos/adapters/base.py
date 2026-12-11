"""Adapter abstraction: everything above layer 1 talks to a ``FieldAdapter`` and receives canonical ``Sample``s; whether the bytes come from
a real RTU/meter/inverter/PMU (``LiveFieldAdapter``) or from the simulator (``SimulationAdapter``) is a deployment choice, not a code change."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..l1_twin.pal import Command, Sample


class FieldAdapter(ABC):
    kind = "abstract"

    @abstractmethod
    def poll(self) -> list[Sample]:
        """One acquisition cycle. Must not raise on a field/network fault: return [] (or INVALID samples) and report through ``health``."""

    @abstractmethod
    def write(self, cmd: Command) -> None:
        """Send an ALREADY-AUTHORISED command (see ot_security.ActuationGuard). Raises on failure."""

    @abstractmethod
    def health(self) -> dict: ...

    def close(self) -> None:  # pragma: no cover - default no-op
        pass
