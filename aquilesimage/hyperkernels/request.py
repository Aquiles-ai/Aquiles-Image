from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
from typing import Any, Dict, Optional


@dataclasses.dataclass
class HyperKernelsRequest:
    """A single in-flight image generation request."""

    request_id: str
    prompt: str
    n: int
    height: int
    width: int
    num_inference_steps: int
    seed: Optional[int]
    generate_kwargs: Dict[str, Any]
    future: "asyncio.Future[Any]"
    loop: asyncio.AbstractEventLoop
    submitted_at: float = dataclasses.field(default_factory=time.monotonic)
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    started_at: float = 0.0
    finished_at: float = 0.0
    steps_done: int = 0

    @property
    def pixels(self) -> int:
        return max(1, self.width) * max(1, self.height) * max(1, self.n)

    @property
    def rows(self) -> int:
        """Activation rows this request adds to a fused denoiser forward.

        Classifier-free guidance concatenates the conditional and
        unconditional latents, so a guided request needs two rows per image.
        When guidance_scale is not supplied we assume the pipeline default
        enables CFG (conservative for admission budgets).
        """
        guidance = self.generate_kwargs.get("guidance_scale")
        try:
            guided = guidance is None or float(guidance) > 1.0
        except (TypeError, ValueError):
            guided = True
        return max(1, int(self.n)) * (2 if guided else 1)
