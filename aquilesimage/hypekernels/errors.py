from __future__ import annotations


class HypeKernelsUnavailable(RuntimeError):
    """Raised when the HypeKernels engine is not available or not running."""


class HypeKernelsRequestCancelled(Exception):
    """Raised internally when a running request is cancelled."""
