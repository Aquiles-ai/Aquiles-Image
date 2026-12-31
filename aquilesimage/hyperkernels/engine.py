from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from typing import Any, Dict, Optional

from .adapter import DiffusersBatchAdapter, LaunchCapabilities
from .backend import DiffusersBatchBackend
from .config import HyperKernelsConfig
from .errors import HyperKernelsUnavailable
from .request import HyperKernelsRequest
from .scheduler import HyperKernelsScheduler

logger = logging.getLogger(__name__)

_TRANSPORT_KWARGS = frozenset(
    {
        "device",
        "timeout",
        "use_glm",
        "request_id",
        "progressor",
        "_priority_managed",
    }
)


class HyperKernelsEngine:
    """High-level continuous batching engine facade for one loaded pipeline."""

    def __init__(
        self,
        pipeline: Any,
        adapter: DiffusersBatchAdapter,
        config: HyperKernelsConfig,
        launch: Optional[LaunchCapabilities] = None,
        execution_gate: Optional[Any] = None,
    ):
        self._pipeline = pipeline
        self._adapter = adapter
        self._config = config
        self._execution_gate = execution_gate or threading.RLock()
        self._lock = threading.Lock()
        self._scheduler: Optional[HyperKernelsScheduler] = None
        self._unavailable_reason = (
            "HyperKernels is disabled"
            if not config.enabled
            else adapter.validate(pipeline, launch)
        )
        self._backend: Optional[DiffusersBatchBackend] = None
        if self._unavailable_reason is None:
            self._backend = DiffusersBatchBackend(pipeline, config, adapter)

    @property
    def config(self) -> HyperKernelsConfig:
        return self._config

    @property
    def adapter_name(self) -> str:
        return self._adapter.name

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    @property
    def execution_gate(self) -> threading.RLock:
        return self._execution_gate

    @property
    def started(self) -> bool:
        scheduler = self._scheduler
        return scheduler is not None and scheduler.started

    @property
    def available(self) -> bool:
        return self._unavailable_reason is None

    def start(self) -> None:
        if self._unavailable_reason is not None:
            raise HyperKernelsUnavailable(self._unavailable_reason)
        with self._lock:
            if self._scheduler is not None and self._scheduler.started:
                return
            assert self._backend is not None
            scheduler = HyperKernelsScheduler(
                self._config,
                self._backend,
                execution_gate=self._execution_gate,
            )
            try:
                scheduler.start()
            except BaseException:
                try:
                    self._backend.close()
                except Exception:  # noqa: BLE001
                    pass
                raise
            self._scheduler = scheduler

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            scheduler = self._scheduler
            self._scheduler = None
        if scheduler is not None:
            scheduler.shutdown(timeout=timeout)

    def _clean_kwargs(self, generate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: value
            for key, value in (generate_kwargs or {}).items()
            if key not in _TRANSPORT_KWARGS
        }

    def accepts_result(
        self,
        *,
        prompt: Any,
        image: Any = None,
        height: Any = 1024,
        width: Any = 1024,
        num_inference_steps: Any = 30,
        num_images_per_prompt: Any = 1,
        seed: Any = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Return a fallback reason, or ``None`` when the engine can run this."""

        if self._unavailable_reason is not None:
            return self._unavailable_reason
        if not self.started:
            return "HyperKernels engine is not started"
        if image is not None:
            return "image-to-image requests are not supported by this adapter yet"
        if isinstance(prompt, (list, tuple)):
            return "multi-prompt requests use the legacy batch path"
        if not isinstance(prompt, str):
            return "prompt must be a string"
        try:
            n = int(num_images_per_prompt)
            steps = int(num_inference_steps)
            h = int(height)
            w = int(width)
        except (TypeError, ValueError):
            return "non-integer generation parameters"
        if n < 1:
            return "num_images_per_prompt must be >= 1"
        if n > self._config.max_num_images:
            return (
                f"n={n} exceeds hyperkernels_max_num_images="
                f"{self._config.max_num_images}"
            )
        if steps < 1:
            return "num_inference_steps must be >= 1"
        if h <= 0 or w <= 0:
            return "height and width must be positive"
        if seed is not None:
            try:
                int(seed)
            except (TypeError, ValueError):
                return "seed must be an integer or None"
        cleaned = self._clean_kwargs(generate_kwargs or {})
        probe = HyperKernelsRequest(
            request_id="probe",
            prompt=prompt,
            n=n,
            height=h,
            width=w,
            num_inference_steps=steps,
            seed=seed,
            generate_kwargs=cleaned,
            future=None,  # type: ignore[arg-type]
            loop=None,  # type: ignore[arg-type]
        )
        return self._adapter.request_ineligibility_reason(self._pipeline, probe)

    async def submit(
        self,
        *,
        prompt: str,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 30,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
        request_id: Optional[str] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        scheduler = self._scheduler
        if scheduler is None or not scheduler.started:
            raise HyperKernelsUnavailable("HyperKernels engine is not started")
        loop = asyncio.get_running_loop()
        request = HyperKernelsRequest(
            request_id=request_id or f"hk-{uuid.uuid4().hex[:12]}",
            prompt=prompt,
            n=int(num_images_per_prompt),
            height=int(height),
            width=int(width),
            num_inference_steps=int(num_inference_steps),
            seed=seed,
            generate_kwargs=self._clean_kwargs(generate_kwargs or {}),
            future=loop.create_future(),
            loop=loop,
            submitted_at=time.monotonic(),
        )
        return await scheduler.submit(request)

    def stats(self) -> Dict[str, Any]:
        scheduler = self._scheduler
        if scheduler is None:
            return {
                "enabled": self._unavailable_reason is None,
                "started": False,
                "adapter": self._adapter.name,
                "reason": self._unavailable_reason,
            }
        data = scheduler.describe_stats()
        data["enabled"] = True
        data["started"] = scheduler.started
        data["adapter"] = self._adapter.name
        return data

    def stats_text(self) -> str:
        data = self.stats()
        if not data.get("started"):
            reason = data.get("reason") or "not started"
            return f"\nHyperKernels Status:\n  Adapter: {data.get('adapter')}\n  State: {reason}"
        fusion = data.get("fusion", {})
        denoise = fusion.get("denoise", {})
        text = " ".join(
            f"{key}:fused={value.get('fused_calls', 0)}/solo={value.get('solo_calls', 0)}"
            for key, value in fusion.items()
            if key.startswith("text.") and isinstance(value, dict)
        )
        return (
            "\nHyperKernels Status:\n"
            f"  Adapter: {data.get('adapter')}\n"
            f"  Submitted: {data.get('submitted', 0)} Completed: {data.get('completed', 0)} "
            f"Errors: {data.get('errors', 0)} Cancelled: {data.get('cancelled', 0)}\n"
            f"  Waiting: {data.get('waiting', 0)} Active: {data.get('active', 0)} "
            f"Max Seq: {data.get('max_num_seqs_current', 0)}\n"
            f"  OOM Backoffs: {data.get('oom_backoffs', 0)}\n"
            f"  Denoise: fused={denoise.get('fused_calls', 0)} "
            f"solo={denoise.get('solo_calls', 0)} "
            f"fused_rows={denoise.get('fused_rows', 0)} "
            f"fusion_errors={denoise.get('fusion_errors', 0)} "
            f"max_group_rows={denoise.get('max_group_rows', 0)}\n"
            f"  Text: {text}"
        )
