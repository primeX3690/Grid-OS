"""Optional native acceleration entry point; all Python engines remain available."""
from __future__ import annotations

try:
    import gridos_native as extension
except (ImportError, OSError):
    extension = None


NATIVE_AVAILABLE = extension is not None
