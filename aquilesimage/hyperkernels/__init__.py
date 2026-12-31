from .adapter import (
    DiffusersBatchAdapter,
    LaunchCapabilities,
    adapter_for_pipeline,
)
from .backend import DiffusersBatchBackend
from .config import HyperKernelsConfig
from .engine import HyperKernelsEngine
from .errors import (
    HyperKernelsRequestCancelled,
    HyperKernelsUnavailable,
)
from .fusion import (
    BatchCoordinator,
    ForwardCoalescer,
    FusionError,
    fuse_tree,
    split_tree,
)
from .request import HyperKernelsRequest
from .scheduler import HyperKernelsBackend, HyperKernelsScheduler

__all__ = [
    "BatchCoordinator",
    "DiffusersBatchAdapter",
    "DiffusersBatchBackend",
    "ForwardCoalescer",
    "FusionError",
    "HyperKernelsBackend",
    "HyperKernelsConfig",
    "HyperKernelsEngine",
    "HyperKernelsRequest",
    "HyperKernelsRequestCancelled",
    "HyperKernelsScheduler",
    "HyperKernelsUnavailable",
    "LaunchCapabilities",
    "adapter_for_pipeline",
    "fuse_tree",
    "split_tree",
]

# Concrete pipeline adapters live in aquilesimage.pipelines.image.adapters.
# Re-export StableDiffusion3Adapter from the engine package root via a lazy
# loader so importing it does not reintroduce an import cycle.
_LAZY_EXPORTS = {
    "StableDiffusion3Adapter": (
        "aquilesimage.pipelines.image.adapters",
        "StableDiffusion3Adapter",
    ),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
