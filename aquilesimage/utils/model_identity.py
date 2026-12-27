"""Model identity helpers: served aliases and reference pipeline overrides."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from aquilesimage.models import ImageModel, VideoModels

NATIVE_IMAGE_MODELS: frozenset[str] = frozenset(model.value for model in ImageModel)
VIDEO_MODEL_IDS: frozenset[str] = frozenset(model.value for model in VideoModels)

# Krea2 style LoRA entries depend on a fixed base model plus a registry adapter;
# they are not reusable pipeline implementations for arbitrary checkpoints.
_KREA2_LORA_MODELS: frozenset[str] = frozenset({
    ImageModel.KREA2RETROANIME.value,
    ImageModel.KREA2SUNSET.value,
    ImageModel.KREA2VINTAGE.value,
    ImageModel.KREA2RAINBOW.value,
    ImageModel.KREA2DARKB.value,
    ImageModel.KREA2DOTMA.value,
    ImageModel.KREA2KDS.value,
    ImageModel.KREA2SOFT.value,
})

REFERENCE_PIPELINE_MODELS: frozenset[str] = NATIVE_IMAGE_MODELS - _KREA2_LORA_MODELS


def normalize_model_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str):
        value = str(value)
    value = value.strip()
    return value or None


def parse_served_model_names(raw: Any) -> list[str]:
    """Normalize repeated CLI values or config lists into unique model ids."""
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        raise ValueError("served_model_name must be a string or a list of strings.")

    names: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError("served_model_name must contain only strings.")
        for part in item.split(","):
            name = part.strip()
            if name and name not in names:
                names.append(name)
    return names


def public_model_names(loaded_model: str, served_model_name: Any = None) -> list[str]:
    aliases = parse_served_model_names(served_model_name)
    return aliases if aliases else [loaded_model]


def resolve_requested_model(
    requested: Any,
    loaded_model: str,
    served_model_name: Any = None,
) -> Optional[str]:
    """Return the loaded model id when requested is served, otherwise None.

    When no ``model`` is sent, the loaded model is used. Both configured aliases
    and the canonical loaded model id are accepted.
    """
    requested_id = normalize_model_name(requested)
    if requested_id is None:
        return loaded_model
    aliases = parse_served_model_names(served_model_name)
    if requested_id == loaded_model or requested_id in aliases:
        return loaded_model
    return None


def validate_model_identity_config(
    *,
    model: Any,
    served_model_name: Any = None,
    model_reference_pipeline: Any = None,
    auto_pipeline: Optional[bool] = None,
) -> tuple[list[str], Optional[str]]:
    """Validate and normalize model alias/reference settings.

    Raises ValueError so callers (CLI, config loading) can fail with an
    actionable message before loading weights.
    """
    model_id = normalize_model_name(model) or ""
    aliases = parse_served_model_names(served_model_name)
    reference = normalize_model_name(model_reference_pipeline)

    if auto_pipeline and reference is not None:
        raise ValueError(
            "--model-reference-pipeline cannot be combined with --auto-pipeline."
        )

    if reference is not None:
        if reference in VIDEO_MODEL_IDS:
            raise ValueError("--model-reference-pipeline only supports image models.")
        if reference in _KREA2_LORA_MODELS:
            raise ValueError(
                f"'{reference}' is a Krea2 LoRA style entry and cannot be used as "
                "--model-reference-pipeline; use a base model implementation instead."
            )
        if reference not in REFERENCE_PIPELINE_MODELS:
            raise ValueError(
                f"Unsupported --model-reference-pipeline '{reference}'. "
                "It must be one of the natively supported image models."
            )
        if model_id in VIDEO_MODEL_IDS:
            raise ValueError("--model-reference-pipeline only supports image models.")
        if model_id.startswith("gguf:"):
            raise ValueError("--model-reference-pipeline cannot be used with GGUF models.")
        if model_id in NATIVE_IMAGE_MODELS and model_id != reference:
            raise ValueError(
                f"Model '{model_id}' is natively supported and does not need "
                f"--model-reference-pipeline. Remove the flag or set it to '{model_id}'."
            )

    return aliases, reference
