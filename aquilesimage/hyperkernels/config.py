from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict


_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off", ""}


def _parse_bool(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_VALUES:
            return True
        if lowered in _FALSE_VALUES:
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _parse_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_float(name: str, value: Any, minimum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


@dataclasses.dataclass(frozen=True)
class HyperKernelsConfig:
    """Runtime configuration for the HyperKernels continuous batching engine."""

    enabled: bool = True
    max_num_seqs: int = 4
    max_num_images: int = 16
    max_num_pixels: int = 8 * 1024 * 1024
    delay_ms: float = 10.0
    fusion_window_ms: float = 5.0
    text_fusion_window_ms: float = 2.0
    coalesce_text_encoder: bool = True
    embedding_cache_size: int = 16
    vae_decode_overlap: bool = True

    def __post_init__(self) -> None:
        max_num_seqs = _parse_int("max_num_seqs", self.max_num_seqs, 1)
        max_num_images = _parse_int("max_num_images", self.max_num_images, 1)
        max_num_pixels = _parse_int("max_num_pixels", self.max_num_pixels, 1)
        delay_ms = _parse_float("delay_ms", self.delay_ms, 0.0)
        fusion_window_ms = _parse_float("fusion_window_ms", self.fusion_window_ms, 0.0)
        text_fusion_window_ms = _parse_float(
            "text_fusion_window_ms", self.text_fusion_window_ms, 0.0
        )
        embedding_cache_size = _parse_int(
            "embedding_cache_size", self.embedding_cache_size, 0
        )
        enabled = _parse_bool("enabled", self.enabled)
        coalesce = _parse_bool("coalesce_text_encoder", self.coalesce_text_encoder)
        overlap = _parse_bool("vae_decode_overlap", self.vae_decode_overlap)
        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "max_num_seqs", max_num_seqs)
        object.__setattr__(self, "max_num_images", max_num_images)
        object.__setattr__(self, "max_num_pixels", max_num_pixels)
        object.__setattr__(self, "delay_ms", delay_ms)
        object.__setattr__(self, "fusion_window_ms", fusion_window_ms)
        object.__setattr__(self, "text_fusion_window_ms", text_fusion_window_ms)
        object.__setattr__(self, "coalesce_text_encoder", coalesce)
        object.__setattr__(self, "embedding_cache_size", embedding_cache_size)
        object.__setattr__(self, "vae_decode_overlap", overlap)

    @property
    def max_fused_rows(self) -> int:
        # Guided requests contribute two CFG rows per image. One request is
        # always admitted alone even when it exceeds the soft budget.
        return max(self.max_num_images * 2, 2)

    @classmethod
    def from_mapping(
        cls, mapping: Dict[str, Any], *, prefix: str = "hyperkernels_"
    ) -> "HyperKernelsConfig":
        kwargs: Dict[str, Any] = {}
        for field in dataclasses.fields(cls):
            if field.name == "enabled":
                key = prefix.rstrip("_")
            else:
                key = f"{prefix}{field.name}"
            if key in mapping and mapping[key] is not None:
                kwargs[field.name] = mapping[key]
        return cls(**kwargs)

    def describe(self) -> str:
        return (
            "HyperKernels enabled: "
            f"max_num_seqs={self.max_num_seqs}, "
            f"max_num_images={self.max_num_images}, "
            f"max_num_pixels={self.max_num_pixels}, "
            f"delay_ms={self.delay_ms}, "
            f"fusion_window_ms={self.fusion_window_ms}, "
            f"coalesce_text_encoder={self.coalesce_text_encoder}, "
            f"text_fusion_window_ms={self.text_fusion_window_ms}, "
            f"embedding_cache_size={self.embedding_cache_size}, "
            f"vae_decode_overlap={self.vae_decode_overlap}"
        )
