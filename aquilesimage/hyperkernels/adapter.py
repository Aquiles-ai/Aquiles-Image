from __future__ import annotations

import dataclasses
import inspect
import random
from typing import Any, Dict, List, Optional, Tuple

import torch

from .errors import HyperKernelsRequestCancelled
from .request import HyperKernelsRequest

_MAX_SEED = 10_000_000


@dataclasses.dataclass(frozen=True)
class LaunchCapabilities:
    """Launch-time settings that can make forward coalescing unsafe."""

    cpu_offload: bool = False
    load_lora: bool = False
    dist_inf: bool = False
    mode: str = "eager"


def _is_compiled(module: Any) -> bool:
    if module is None:
        return False
    if type(module).__name__ == "OptimizedModule":
        return True
    if hasattr(module, "_orig_mod"):
        return True
    forward = getattr(module, "forward", None)
    if forward is not None and hasattr(forward, "_torchdynamo_orig_callable"):
        return True
    return False


def _is_quantized(module: Any) -> bool:
    if module is None:
        return False
    config = getattr(module, "config", None)
    if getattr(config, "quantization_config", None) is not None:
        return True
    if getattr(module, "quantization_config", None) is not None:
        return True
    module_name = type(module).__module__.lower()
    if "bitsandbytes" in module_name or "auto_gptq" in module_name or "awq" in module_name:
        return True
    class_name = type(module).__name__.lower()
    for marker in ("nf4", "int4", "int8", "bnb", "quantized"):
        if marker in class_name:
            return True
    return False


def _has_peft(module: Any) -> bool:
    if module is None:
        return False
    try:
        if getattr(module, "peft_config", None):
            return True
        if getattr(module, "_hf_peft_config_loaded", False):
            return True
        active_adapters = getattr(module, "active_adapters", None)
        if callable(active_adapters):
            try:
                if active_adapters():
                    return True
            except Exception:  # noqa: BLE001 - diffusers raises when no adapter is loaded
                pass
        elif active_adapters:
            return True
    except Exception:  # noqa: BLE001 - probing optional properties must be safe
        return True
    return False


def _has_accelerate_hooks(module: Any) -> bool:
    if module is None:
        return False
    if getattr(module, "_hf_hook", None) is not None:
        return True
    if getattr(module, "hf_device_map", None):
        return True
    return False


def _pipeline_device(pipeline: Any) -> torch.device:
    """Device the pipeline executes on rather than the host default."""

    try:
        device = getattr(pipeline, "_execution_device", None)
    except Exception:  # noqa: BLE001 - optional diffusers property
        device = None
    if device is not None:
        try:
            return torch.device(device)
        except (TypeError, RuntimeError):
            pass
    for attr in (
        "transformer",
        "unet",
        "dit",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
    ):
        module = getattr(pipeline, attr, None)
        if isinstance(module, torch.nn.Module):
            try:
                return next(module.parameters()).device
            except (AttributeError, StopIteration, TypeError):
                continue
    return torch.device("cpu")


class DiffusersBatchAdapter:
    """Per-pipeline contract used by the generic diffusers backend.

    Subclasses declare which diffusers pipeline class they support and how to
    build one request's pipeline call. Only standard single-denoiser loops
    should implement this adapter; custom loops keep using the legacy path.
    """

    name: str = "diffusers"
    supported_classes: frozenset[str] = frozenset()
    denoiser_attrs: Tuple[str, ...] = ("transformer", "unet", "dit")
    text_encoder_attrs: Tuple[str, ...] = (
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
    )
    supports_text_coalescing: bool = True
    supports_embedding_cache: bool = True
    supports_vae_decode: bool = True

    def denoiser_module(self, pipeline: Any) -> Optional[torch.nn.Module]:
        for attr in self.denoiser_attrs:
            module = getattr(pipeline, attr, None)
            if isinstance(module, torch.nn.Module):
                return module
            if (
                isinstance(module, (list, tuple))
                and module
                and isinstance(module[0], torch.nn.Module)
            ):
                return module[0]
        return None

    def text_encoder_modules(self, pipeline: Any) -> List[Tuple[str, torch.nn.Module]]:
        modules: List[Tuple[str, torch.nn.Module]] = []
        for attr in self.text_encoder_attrs:
            module = getattr(pipeline, attr, None)
            if isinstance(module, torch.nn.Module):
                modules.append((attr, module))
        return modules

    def validate(
        self,
        pipeline: Any,
        launch: Optional[LaunchCapabilities] = None,
    ) -> Optional[str]:
        """Return ``None`` when the pipeline supports coalesced batching."""

        if pipeline is None:
            return "pipeline is not loaded"
        if launch is not None:
            if launch.cpu_offload:
                return "cpu_offload cannot be combined with HyperKernels batching"
            if launch.load_lora:
                return "launch-time LoRA adapters are not supported by HyperKernels batching"
            if launch.dist_inf:
                return "distributed inference uses its own worker path"
        if type(pipeline).__name__ not in self.supported_classes:
            return (
                f"pipeline {type(pipeline).__name__} is not supported by "
                f"HyperKernels adapter {self.name!r}"
            )
        denoiser = self.denoiser_module(pipeline)
        if denoiser is None:
            return "pipeline has no batchable denoiser module"
        if _is_compiled(denoiser):
            return "compiled denoiser modules are not supported"
        if _is_quantized(denoiser):
            return "quantized denoiser modules are not supported"
        if _has_peft(denoiser):
            return "denoiser PEFT/LoRA adapters are not supported"
        if _has_accelerate_hooks(denoiser) or getattr(pipeline, "hf_device_map", None):
            return "accelerate offload/device_map hooks are not supported"
        for _, module in self.text_encoder_modules(pipeline):
            if _is_compiled(module) or _is_quantized(module) or _has_peft(module):
                return "compiled, quantized or PEFT text encoders are not supported"
            if _has_accelerate_hooks(module):
                return "accelerate hooks on text encoders are not supported"
        vae = getattr(pipeline, "vae", None)
        if isinstance(vae, torch.nn.Module):
            if _is_compiled(vae) or _is_quantized(vae) or _has_peft(vae):
                return "compiled, quantized or PEFT VAE modules are not supported"
            if _has_accelerate_hooks(vae):
                return "accelerate hooks on the VAE are not supported"
        scheduler = getattr(pipeline, "scheduler", None)
        if scheduler is None:
            return "pipeline has no scheduler"
        try:
            inspect.signature(type(pipeline).__call__)
        except (TypeError, ValueError):
            return "pipeline call signature cannot be inspected"
        return None

    def request_ineligibility_reason(
        self, pipeline: Any, request: HyperKernelsRequest
    ) -> Optional[str]:
        return None

    def build_call_kwargs(
        self, pipeline: Any, request: HyperKernelsRequest
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def make_step_callback(self, pipeline: Any, request: HyperKernelsRequest):
        def on_step_end(*callback_args):
            callback_kwargs = callback_args[-1] if callback_args else {}
            if request.cancel_event.is_set():
                raise HyperKernelsRequestCancelled()
            try:
                step = int(callback_args[-3])
            except (IndexError, TypeError, ValueError):
                step = 0
            request.steps_done = max(request.steps_done, step + 1)
            return callback_kwargs

        return on_step_end

    def make_generators(
        self, pipeline: Any, request: HyperKernelsRequest
    ) -> List[torch.Generator]:
        device = _pipeline_device(pipeline)
        generators: List[torch.Generator] = []
        for _ in range(max(1, int(request.n))):
            generator = torch.Generator(device=device)
            if request.seed is not None:
                seed = int(request.seed)
            else:
                seed = random.SystemRandom().randrange(_MAX_SEED)
            generator.manual_seed(seed)
            generators.append(generator)
        return generators


def adapter_for_pipeline(
    pipeline: Any, launch: Optional[LaunchCapabilities] = None
) -> Optional[DiffusersBatchAdapter]:
    """Pick the HyperKernels adapter for a loaded pipeline, if one exists.

    Concrete adapters live under ``aquilesimage.pipelines.image.adapters``.
    They are imported lazily on purpose: a top-level import here would make
    the core engine depend on the pipeline layer while that layer imports the
    engine base classes, creating a circular import.
    """

    from aquilesimage.pipelines.image.adapters import StableDiffusion3Adapter

    for adapter_cls in (StableDiffusion3Adapter,):
        adapter = adapter_cls()
        if adapter.validate(pipeline, launch) is None:
            return adapter
    return None
