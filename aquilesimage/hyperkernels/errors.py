from __future__ import annotations


class HyperKernelsUnavailable(RuntimeError):
    """Raised when the HyperKernels engine is not available or not running."""


class HyperKernelsRequestCancelled(Exception):
    """Raised internally when a running request is cancelled."""
