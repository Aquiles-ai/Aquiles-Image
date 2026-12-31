from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from typing import Any, Dict, List, Optional

from .config import HyperKernelsConfig
from .errors import HyperKernelsRequestCancelled, HyperKernelsUnavailable
from .fusion import is_oom_error
from .request import HyperKernelsRequest

logger = logging.getLogger(__name__)


class HyperKernelsBackend:
    """Execution backend contract implemented by the diffusers backend."""

    max_rows: int = 32

    def prepare(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def run(self, request: HyperKernelsRequest) -> List[Any]:  # pragma: no cover
        raise NotImplementedError

    def format(self, request: HyperKernelsRequest, images: List[Any]) -> Any:
        return images


class HyperKernelsScheduler:
    """Admission scheduler and worker pool for continuous image batching.

    The scheduler owns the request queue and the worker threads that execute
    whole pipeline calls. Step-level batching happens inside the denoiser
    coalescer (see :mod:`.fusion`); from the scheduler's point of view each
    request simply runs to completion in a worker thread while sharing fused
    forward passes with the other in-flight requests.
    """

    def __init__(
        self,
        config: HyperKernelsConfig,
        backend: HyperKernelsBackend,
        execution_gate: Optional[Any] = None,
        serial_waiting_provider: Optional[Any] = None,
    ):
        self._config = config
        self._backend = backend
        self._execution_gate = execution_gate
        self._serial_waiting_provider = serial_waiting_provider
        self._started = False
        self._closed = False
        self._cv = threading.Condition()
        self._waiting: List[HyperKernelsRequest] = []
        self._waiting_ids: set[str] = set()
        self._active: Dict[str, HyperKernelsRequest] = {}
        self._ids: Dict[str, HyperKernelsRequest] = {}
        self._tasks: "queue.Queue[Optional[HyperKernelsRequest]]" = queue.Queue()
        self._finished: List[Any] = []
        self._control_thread: Optional[threading.Thread] = None
        self._worker_threads: List[threading.Thread] = []
        self._gate_held = False
        self._admission_deadline: Optional[float] = None
        self._active_images = 0
        self._active_pixels = 0
        self._active_rows = 0
        self._max_seqs_current = max(1, config.max_num_seqs)
        self._stopping = False
        self.stats = {
            "submitted": 0,
            "completed": 0,
            "cancelled": 0,
            "errors": 0,
            "oom_backoffs": 0,
            "max_active": 0,
            "total_queue_ms": 0.0,
            "total_latency_ms": 0.0,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def started(self) -> bool:
        return self._started and not self._closed

    def start(self) -> None:
        if self._started:
            return
        if self._closed:
            raise HyperKernelsUnavailable("HyperKernels scheduler is shut down")
        self._backend.prepare()
        pool_size = int(
            getattr(self._backend, "pool_size", self._config.max_num_seqs)
            or self._config.max_num_seqs
        )
        self._max_seqs_current = max(1, min(self._config.max_num_seqs, pool_size))
        self._started = True
        self._closed = False
        self._control_thread = threading.Thread(
            target=self._control_loop,
            name="hyperkernels-scheduler-control",
            daemon=True,
        )
        self._control_thread.start()
        for index in range(self._max_seqs_current):
            thread = threading.Thread(
                target=self._worker_loop,
                name=f"hyperkernels-worker-{index}",
                daemon=True,
            )
            thread.start()
            self._worker_threads.append(thread)

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._cv:
            if self._closed:
                return
            self._closed = True
            while self._waiting:
                request = self._pop_waiting_locked(0)
                self._finished.append((request, None, None, True))
            self._cv.notify_all()
        # The control thread owns the execution-gate RLock and releases it in
        # its own thread. It must also stop dispatching before the workers
        # receive the sentinel, otherwise a request could be enqueued after the
        # only worker has exited.
        if self._control_thread is not None:
            self._control_thread.join(timeout=timeout)
        for _ in self._worker_threads:
            self._tasks.put(None)
        for thread in self._worker_threads:
            thread.join(timeout=timeout)
        workers_alive = any(thread.is_alive() for thread in self._worker_threads)
        with self._cv:
            finished = list(self._finished)
            self._finished = []
            pending = list(self._active.values())
            self._active = {}
            self._ids = {}
            self._waiting = []
            self._waiting_ids = set()
            self._active_images = 0
            self._active_pixels = 0
            self._active_rows = 0
        for request, images, error, cancelled in finished:
            self._resolve(request, result=images, error=error, cancelled=cancelled)
        for request in pending:
            self._resolve(request, cancelled=True)
        self._update_backend_activity()
        self._started = False
        if workers_alive:
            # Closing the backend would uninstall the forward wrapper while a
            # still-running pipeline call is using it. On teardown it is safer
            # to leave the runtime allocated than to pull it from under a
            # worker; the process is about to exit.
            logger.warning(
                "HyperKernels workers did not stop within %.1fs; "
                "skipping backend teardown to avoid use-after-close",
                timeout,
            )
        else:
            try:
                self._backend.close()
            except Exception:  # noqa: BLE001
                logger.exception("Failed to close HyperKernels backend")
        if self._gate_held:
            # The RLock must be released by the thread that acquired it (the
            # control thread); releasing it here would raise and mask the real
            # shutdown result.
            logger.warning(
                "HyperKernels execution gate was still held after shutdown"
            )

    # ------------------------------------------------------------------
    # Submission / cancellation (event-loop thread)
    # ------------------------------------------------------------------
    async def submit(self, request: HyperKernelsRequest) -> Any:
        if not self.started:
            raise HyperKernelsUnavailable("HyperKernels scheduler is not running")
        with self._cv:
            if self._closed or not self._started:
                raise HyperKernelsUnavailable("HyperKernels scheduler is not running")
            if request.request_id in self._ids:
                raise ValueError(f"Duplicate HyperKernels request id: {request.request_id}")
            self._ids[request.request_id] = request
            self._waiting.append(request)
            self._waiting_ids.add(request.request_id)
            self.stats["submitted"] += 1
            self._cv.notify_all()
        try:
            return await request.future
        except asyncio.CancelledError:
            # The await may resume after the ID has already been reused by a
            # retry; only cancel the request this submit actually created.
            self.cancel(request.request_id, owner=request)
            raise

    def cancel(
        self, request_id: str, *, owner: Optional[HyperKernelsRequest] = None
    ) -> bool:
        with self._cv:
            request = self._ids.get(request_id)
            if request is None or (owner is not None and request is not owner):
                return False
            request.cancel_event.set()
            if request_id in self._waiting_ids:
                self._remove_waiting_locked(request)
                self._ids.pop(request_id, None)
                self._finished.append((request, None, None, True))
            self._cv.notify_all()
        return True

    def _remove_waiting_locked(self, request: HyperKernelsRequest) -> None:
        self._waiting = [item for item in self._waiting if item is not request]
        self._waiting_ids.discard(request.request_id)

    def _pop_waiting_locked(self, index: int) -> HyperKernelsRequest:
        request = self._waiting.pop(index)
        self._waiting_ids.discard(request.request_id)
        return request

    def _serial_waiting(self) -> bool:
        if self._serial_waiting_provider is None:
            return False
        try:
            return int(self._serial_waiting_provider()) > 0
        except Exception:  # noqa: BLE001 - scheduling hint must not break batching
            return False

    # ------------------------------------------------------------------
    # Control thread
    # ------------------------------------------------------------------
    def _fits_budget(self, request: HyperKernelsRequest) -> bool:
        if (
            self._active_images + request.n > self._config.max_num_images
            or self._active_pixels + request.pixels > self._config.max_num_pixels
            or self._active_rows + request.rows > self._config.max_fused_rows
        ):
            return False
        return True

    def _dispatch_locked(self, request: HyperKernelsRequest) -> None:
        request.started_at = time.monotonic()
        self._active[request.request_id] = request
        self._active_images += request.n
        self._active_pixels += request.pixels
        self._active_rows += request.rows
        self.stats["max_active"] = max(self.stats["max_active"], len(self._active))

    def _update_backend_activity(self) -> None:
        setter = getattr(self._backend, "set_active_requests", None)
        if callable(setter):
            try:
                setter(len(self._active))
            except Exception:  # noqa: BLE001 - observability must not fail
                pass

    def _finalize_locked(self) -> List[Any]:
        to_resolve = []
        while self._finished:
            request, images, error, cancelled = self._finished.pop(0)
            if self._active.pop(request.request_id, None) is not None:
                self._active_images = max(0, self._active_images - request.n)
                self._active_pixels = max(0, self._active_pixels - request.pixels)
                self._active_rows = max(0, self._active_rows - request.rows)
            if self._ids.get(request.request_id) is request:
                self._ids.pop(request.request_id, None)
            request.finished_at = time.monotonic()
            if request.started_at:
                self.stats["total_queue_ms"] += (
                    request.started_at - request.submitted_at
                ) * 1000.0
                self.stats["total_latency_ms"] += (
                    request.finished_at - request.submitted_at
                ) * 1000.0
            if cancelled:
                self.stats["cancelled"] += 1
                to_resolve.append((request, None, None, True))
            elif error is not None:
                self.stats["errors"] += 1
                to_resolve.append((request, None, error, False))
            elif request.cancel_event.is_set() and images is None:
                # The worker observed the cancellation before producing output.
                self.stats["cancelled"] += 1
                to_resolve.append((request, None, None, True))
            else:
                self.stats["completed"] += 1
                to_resolve.append((request, images, None, False))
        return to_resolve

    def _resolve_all(self, to_resolve: List[Any]) -> None:
        for request, images, error, cancelled in to_resolve:
            self._resolve(request, result=images, error=error, cancelled=cancelled)

    def _control_loop(self) -> None:
        try:
            self._control_loop_inner()
        except BaseException:  # noqa: BLE001 - never leave callers waiting
            logger.exception("HyperKernels control loop failed")
            self._fail_pending(RuntimeError("HyperKernels control loop failed"))
        finally:
            if self._gate_held and self._execution_gate is not None:
                self._execution_gate.release()
                self._gate_held = False

    def _fail_pending(self, error: BaseException) -> None:
        with self._cv:
            pending = list(self._waiting) + list(self._active.values())
            self._waiting = []
            self._waiting_ids = set()
            self._active = {}
            self._ids = {}
            self._finished = []
        for request in pending:
            self._resolve(request, error=error)

    def _control_loop_inner(self) -> None:
        while True:
            dispatch: List[HyperKernelsRequest] = []
            acquire_gate = False
            release_gate = False
            to_resolve: List[Any] = []
            with self._cv:
                to_resolve = self._finalize_locked()
                self._update_backend_activity()
                if self._closed:
                    if self._waiting:
                        while self._waiting:
                            request = self._pop_waiting_locked(0)
                            self._finished.append((request, None, None, True))
                        to_resolve.extend(self._finalize_locked())
                    if not self._active:
                        break
                    self._resolve_all(to_resolve)
                    self._cv.wait(timeout=0.05)
                    continue
                if self._waiting:
                    serial_waiting = self._serial_waiting()
                    now = time.monotonic()
                    if self._active:
                        # Continuous admission: fill the batch as soon as a
                        # worker becomes free.
                        self._admission_deadline = None
                    elif self._admission_deadline is None:
                        self._admission_deadline = now + self._config.delay_ms / 1000.0
                    if (
                        not serial_waiting
                        and self._admission_deadline is not None
                        and now < self._admission_deadline
                        and len(self._waiting) < self._max_seqs_current
                    ):
                        self._cv.wait(self._admission_deadline - now)
                        self._resolve_all(to_resolve)
                        continue
                    self._admission_deadline = None
                    if any(req.cancel_event.is_set() for req in self._waiting):
                        remaining = []
                        for req in self._waiting:
                            if req.cancel_event.is_set():
                                self._finished.append((req, None, None, True))
                            else:
                                remaining.append(req)
                        self._waiting = remaining
                        self._waiting_ids = {req.request_id for req in remaining}
                    if not serial_waiting:
                        while (
                            self._waiting and len(self._active) < self._max_seqs_current
                        ):
                            picked_index = next(
                                (
                                    index
                                    for index, request in enumerate(self._waiting)
                                    if self._fits_budget(request)
                                ),
                                None,
                            )
                            if picked_index is None:
                                if not self._active:
                                    # Nothing fits an empty batch (a single
                                    # request larger than the budget must still
                                    # make progress); admit the oldest request.
                                    picked_index = 0
                                else:
                                    break
                            request = self._pop_waiting_locked(picked_index)
                            self._dispatch_locked(request)
                            dispatch.append(request)
                    if dispatch:
                        self._update_backend_activity()
                if dispatch and not self._gate_held:
                    acquire_gate = True
                elif not dispatch and not self._active and self._gate_held:
                    release_gate = True
                if not dispatch and not release_gate:
                    self._resolve_all(to_resolve)
                    self._cv.wait(timeout=0.1)
                    continue
            self._resolve_all(to_resolve)
            if acquire_gate and self._execution_gate is not None:
                self._execution_gate.acquire()
                with self._cv:
                    self._gate_held = True
            for request in dispatch:
                self._tasks.put(request)
            if release_gate and self._execution_gate is not None:
                self._execution_gate.release()
                with self._cv:
                    self._gate_held = False
        self._resolve_all(to_resolve)
        self._update_backend_activity()
        if self._gate_held and self._execution_gate is not None:
            self._execution_gate.release()
            self._gate_held = False

    # ------------------------------------------------------------------
    # Worker threads
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while True:
            request = self._tasks.get()
            if request is None:
                return
            if request.cancel_event.is_set():
                with self._cv:
                    self._finished.append((request, None, None, True))
                    self._cv.notify_all()
                continue
            images = None
            error: Optional[BaseException] = None
            cancelled = False
            try:
                images = self._backend.run(request)
            except (HyperKernelsRequestCancelled, asyncio.CancelledError):
                cancelled = True
            except BaseException as exc:  # noqa: BLE001 - per-request isolation
                error = exc
                if is_oom_error(exc):
                    self._handle_oom(exc)
                else:
                    logger.exception(
                        "HyperKernels request %s failed", request.request_id
                    )
            if error is None and not cancelled and images is not None:
                try:
                    images = self._backend.format(request, images)
                except BaseException as exc:  # noqa: BLE001
                    error = exc
            with self._cv:
                self._finished.append((request, images, error, cancelled))
                self._cv.notify_all()

    def _handle_oom(self, exc: BaseException) -> None:
        with self._cv:
            if self._max_seqs_current > 1:
                self._max_seqs_current = max(1, self._max_seqs_current // 2)
            self.stats["oom_backoffs"] += 1
            reduced = self._max_seqs_current
        logger.warning(
            "HyperKernels ran out of memory (%s); reduced concurrency to %d",
            exc,
            reduced,
        )
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _resolve(
        self,
        request: HyperKernelsRequest,
        *,
        result: Any = None,
        error: Optional[BaseException] = None,
        cancelled: bool = False,
    ) -> None:
        def _set() -> None:
            if request.future.done():
                return
            if cancelled:
                request.future.cancel()
            elif error is not None:
                request.future.set_exception(error)
            else:
                request.future.set_result(result)

        try:
            request.loop.call_soon_threadsafe(_set)
        except RuntimeError:  # event loop already closed
            pass

    def describe_stats(self) -> Dict[str, Any]:
        with self._cv:
            stats = dict(self.stats)
            stats["active"] = len(self._active)
            stats["waiting"] = len(self._waiting)
            stats["max_num_seqs_current"] = self._max_seqs_current
        completed = max(1, stats["submitted"])
        stats["avg_queue_ms"] = round(stats["total_queue_ms"] / completed, 2)
        stats["avg_latency_ms"] = round(stats["total_latency_ms"] / completed, 2)
        coordinator_stats = getattr(self._backend, "coordinator_stats", None)
        if coordinator_stats:
            try:
                stats["fusion"] = coordinator_stats
            except Exception:  # noqa: BLE001 - diagnostics only
                pass
        return stats
