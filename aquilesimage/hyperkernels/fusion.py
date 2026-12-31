from __future__ import annotations

import dataclasses
import itertools
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


class FusionError(Exception):
    """Concurrent forward calls cannot be expressed as one fused call."""


def is_tensor(obj: Any) -> bool:
    return isinstance(obj, torch.Tensor)


def iter_tensors(obj: Any):
    if is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from iter_tensors(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from iter_tensors(value)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            yield from iter_tensors(getattr(obj, field.name))


def first_tensor(obj: Any) -> Optional[torch.Tensor]:
    return next(iter_tensors(obj), None)


def contains_tensor_sequence(obj: Any) -> bool:
    """True when a list/tuple carries per-sample tensors.

    Some pipelines (for example Z-Image) pass latents as a list of tensors
    whose leading dimension is the channel count, not a batch row. Such calls
    cannot be concatenated on the batch axis and must run solo.
    """
    if isinstance(obj, (list, tuple)):
        return any(is_tensor(item) or contains_tensor_sequence(item) for item in obj)
    if isinstance(obj, dict):
        return any(contains_tensor_sequence(value) for value in obj.values())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return any(
            contains_tensor_sequence(getattr(obj, field.name))
            for field in dataclasses.fields(obj)
        )
    return False


def rows_of(obj: Any) -> int:
    tensor = first_tensor(obj)
    if tensor is None or tensor.dim() == 0:
        return 1
    return int(tensor.shape[0])


def spec_of(obj: Any, rows: Optional[int] = None):
    """Structural signature; calls can fuse only when their specs match.

    When ``rows`` is provided, the leading dimension of tensors that carry one
    row per batch entry is normalized to ``"B"``. This lets requests with
    different CFG/image counts share a fused forward while still rejecting
    incompatible non-batch dimensions, dtypes or devices.
    """
    if is_tensor(obj):
        if rows is not None and obj.dim() > 0 and int(obj.shape[0]) == int(rows):
            shape = ("B",) + tuple(obj.shape[1:])
        else:
            shape = tuple(obj.shape)
        return ("T", shape, str(obj.dtype), str(obj.device))
    if obj is None:
        return ("None",)
    if isinstance(obj, bool):
        return ("B", obj)
    if isinstance(obj, int):
        return ("I", obj)
    if isinstance(obj, float):
        return ("F", obj)
    if isinstance(obj, str):
        return ("S", obj)
    if isinstance(obj, bytes):
        return ("By", obj)
    if isinstance(obj, (list, tuple)):
        return (
            type(obj).__name__,
            tuple(spec_of(item, rows) for item in obj),
        )
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return (
            "DC",
            type(obj).__name__,
            tuple(
                (field.name, spec_of(getattr(obj, field.name), rows))
                for field in dataclasses.fields(obj)
            ),
        )
    if isinstance(obj, dict):
        return (
            "D",
            tuple((key, spec_of(obj[key], rows)) for key in sorted(obj)),
        )
    return ("O", type(obj).__name__, repr(obj))


def _fuse_tensor(tensors: List[torch.Tensor], rows: List[int]) -> torch.Tensor:
    first = tensors[0]
    for tensor in tensors:
        if tensor.dtype != first.dtype or tensor.device != first.device:
            raise FusionError(
                "cannot fuse tensors with different dtype/device: "
                f"{[(str(t.dtype), str(t.device)) for t in tensors]}"
            )
    if first.dim() == 0:
        return torch.cat(
            [tensor.expand(rows_i) for tensor, rows_i in zip(tensors, rows)], dim=0
        )
    if all(tensor.shape[0] == rows_i for tensor, rows_i in zip(tensors, rows)):
        if not all(tensor.shape[1:] == first.shape[1:] for tensor in tensors):
            raise FusionError(
                "cannot fuse tensors with different non-batch shapes: "
                f"{[tuple(tensor.shape) for tensor in tensors]}"
            )
        return torch.cat(tensors, dim=0)
    if all(tensor.shape == first.shape for tensor in tensors) and all(
        torch.equal(tensor, first) for tensor in tensors
    ):
        # Shared non-batch tensor (for example position IDs).
        return first
    if all(tensor.shape[0] == 1 for tensor in tensors) and all(
        torch.equal(tensor, first) for tensor in tensors
    ):
        return first
    raise FusionError(
        "cannot fuse tensors: "
        f"shapes={[tuple(tensor.shape) for tensor in tensors]} rows={rows}"
    )


def fuse_tree(objs: List[Any], rows: Optional[List[int]] = None) -> Any:
    if not objs:
        raise FusionError("cannot fuse an empty list")
    first = objs[0]
    if rows is None:
        rows = [rows_of(obj) for obj in objs]
    if is_tensor(first):
        return _fuse_tensor(objs, rows)
    if first is None:
        if not all(obj is None for obj in objs):
            raise FusionError("None value mismatch")
        return None
    if isinstance(first, (bool, int, float, str, bytes)):
        if not all(obj == first for obj in objs):
            raise FusionError(f"scalar value mismatch: {first!r}")
        return first
    if isinstance(first, (list, tuple)):
        if not all(type(obj) is type(first) and len(obj) == len(first) for obj in objs):
            raise FusionError("list/tuple shape mismatch")
        fused = [
            fuse_tree([obj[index] for obj in objs], rows) for index in range(len(first))
        ]
        return tuple(fused) if isinstance(first, tuple) else fused
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        if not all(type(obj) is type(first) for obj in objs):
            raise FusionError("dataclass type mismatch")
        return type(first)(
            **{
                field.name: fuse_tree([getattr(obj, field.name) for obj in objs], rows)
                for field in dataclasses.fields(first)
            }
        )
    if isinstance(first, dict):
        keys = set(first)
        if not all(isinstance(obj, dict) and set(obj) == keys for obj in objs):
            raise FusionError("dict keys mismatch")
        return {key: fuse_tree([obj[key] for obj in objs], rows) for key in first}
    if all(obj == first for obj in objs):
        return first
    raise FusionError(f"unsupported argument type {type(first)!r}")


def split_tree(obj: Any, sizes: List[int]) -> List[Any]:
    total = sum(sizes)
    if is_tensor(obj):
        if obj.dim() > 0 and obj.shape[0] == total and len(sizes) > 1:
            return list(torch.split(obj, sizes, dim=0))
        return [obj for _ in sizes]
    if isinstance(obj, (list, tuple)):
        element_parts = [split_tree(item, sizes) for item in obj]
        transposed = [
            [part[index] for part in element_parts] for index in range(len(sizes))
        ]
        return (
            [tuple(row) for row in transposed] if isinstance(obj, tuple) else transposed
        )
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = dataclasses.fields(obj)
        field_parts = {
            field.name: split_tree(getattr(obj, field.name), sizes) for field in fields
        }
        return [
            type(obj)(
                **{field.name: field_parts[field.name][index] for field in fields}
            )
            for index in range(len(sizes))
        ]
    if isinstance(obj, dict):
        dict_parts = {key: split_tree(value, sizes) for key, value in obj.items()}
        return [
            {key: dict_parts[key][index] for key in dict_parts}
            for index in range(len(sizes))
        ]
    if isinstance(obj, (type(None), bool, int, float, str, bytes)):
        return [obj for _ in sizes]
    raise FusionError(f"cannot split fused output of type {type(obj)!r}")


_SHARED_POSITION_KEY_HINTS = ("position", "pos_embed", "pos_emb", "rotary")
_SHARED_POSITION_EXACT = frozenset({"img_ids", "txt_ids"})


def _is_shared_position_kwarg(name: str) -> bool:
    lowered = name.lower()
    if lowered in _SHARED_POSITION_EXACT:
        return True
    # Never treat token/attention ids as broadcast position metadata.
    if lowered in {"input_ids", "token_ids", "attention_mask", "attention_mask_ids"}:
        return False
    return any(hint in lowered for hint in _SHARED_POSITION_KEY_HINTS)


def is_oom_error(exc: BaseException) -> bool:
    oom_types = []
    for attr in ("OutOfMemoryError",):
        oom_type = getattr(torch, attr, None)
        if isinstance(oom_type, type):
            oom_types.append(oom_type)
    cuda = getattr(torch, "cuda", None)
    cuda_oom = getattr(cuda, "OutOfMemoryError", None) if cuda is not None else None
    if isinstance(cuda_oom, type):
        oom_types.append(cuda_oom)
    if oom_types and isinstance(exc, tuple(oom_types)):
        return True
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "out of memory",
            "cuda error: out of memory",
            "cublas_status_alloc_failed",
            "cuda_error_out_of_memory",
        )
    )


def _shared_values_equal(lhs: Any, rhs: Any) -> bool:
    if is_tensor(lhs) or is_tensor(rhs):
        if not (is_tensor(lhs) and is_tensor(rhs)):
            return False
        return (
            lhs.shape == rhs.shape
            and lhs.dtype == rhs.dtype
            and lhs.device == rhs.device
            and bool(torch.equal(lhs, rhs))
        )
    try:
        return bool(lhs == rhs)
    except (TypeError, ValueError):
        return False


def _split_shared_kwargs(
    kwargs_list: List[Dict[str, Any]],
    rows: List[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    shared: Dict[str, Any] = {}
    stripped: List[Dict[str, Any]] = []
    for kwargs in kwargs_list:
        call_kwargs = dict(kwargs)
        for key, value in kwargs.items():
            if not _is_shared_position_kwarg(key):
                continue
            if key in shared:
                if not _shared_values_equal(shared[key], value):
                    raise FusionError(
                        f"shared position tensor {key!r} differs between calls"
                    )
            else:
                shared[key] = value
            call_kwargs.pop(key, None)
        stripped.append(call_kwargs)
    for key, value in list(shared.items()):
        if not is_tensor(value) or value.dim() == 0:
            continue
        leading = int(value.shape[0])
        if leading == 1:
            continue
        if all(int(row) == leading for row in rows):
            shared[key] = torch.cat([value] * len(rows), dim=0)
        elif any(int(row) == leading for row in rows):
            raise FusionError(
                f"shared position tensor {key!r} has ambiguous batch dimension {leading}"
            )
    return stripped, shared


class _PendingCall:
    __slots__ = (
        "spec",
        "args",
        "kwargs",
        "rows",
        "fusible",
        "event",
        "result",
        "error",
    )

    def __init__(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        tensor = first_tensor(args)
        if tensor is None:
            tensor = first_tensor(kwargs)
        if tensor is None or tensor.dim() == 0:
            rows = 1
        else:
            rows = int(tensor.shape[0])
        self.rows = rows
        self.spec = (spec_of(args, rows), spec_of(kwargs, rows))
        self.args = args
        self.kwargs = kwargs
        self.fusible = not any(
            contains_tensor_sequence(arg) for arg in args
        ) and not any(contains_tensor_sequence(value) for value in kwargs.values())
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class BatchCoordinator:
    """Fuses concurrent denoiser/encoder forward calls from worker threads."""

    def __init__(
        self,
        orig_forward: Callable[..., Any],
        window_ms: float = 3.0,
        max_batch: int = 8,
        max_rows: int = 32,
        active_provider: Optional[Callable[[], int]] = None,
    ):
        self._orig_forward = orig_forward
        self._window_s = max(0.0, float(window_ms)) / 1000.0
        self._max_batch = max(1, int(max_batch))
        self._max_rows = max(1, int(max_rows))
        self._active_provider = active_provider
        self._cv = threading.Condition()
        self._pending: List[_PendingCall] = []
        self._closed = False
        self._oom_until = 0.0
        self._thread = threading.Thread(
            target=self._run, name="hyperkernels-coalescer", daemon=True
        )
        self.stats = {
            "solo_calls": 0,
            "fused_calls": 0,
            "fused_rows": 0,
            "fusion_errors": 0,
            "fusion_oom_fallbacks": 0,
            "max_group_rows": 0,
        }
        self._thread.start()

    def submit(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        call = _PendingCall(args, kwargs)
        with self._cv:
            if self._closed:
                return self._orig_forward(*args, **kwargs)
            self._pending.append(call)
            self._cv.notify()
        if not call.event.wait(timeout=600.0):
            raise RuntimeError("HyperKernels forward coalescer timed out")
        if call.error is not None:
            raise call.error
        return call.result

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout=5.0)

    def _collect(self) -> List[_PendingCall]:
        with self._cv:
            while not self._pending and not self._closed:
                self._cv.wait(timeout=1.0)
            if not self._pending:
                return []
            if self._oom_until > time.monotonic():
                # After a fused OOM, run calls solo for a short cooldown so
                # every denoise step does not retry an oversized fused batch.
                return [self._pending.pop(0)]
            if not self._pending[0].fusible:
                return [self._pending.pop(0)]
            window_s = self._window_s
            target_calls = self._max_batch
            if self._active_provider is not None:
                try:
                    active = int(self._active_provider())
                    if active <= 1:
                        window_s = 0.0
                    else:
                        target_calls = min(self._max_batch, active)
                except Exception:  # pragma: no cover - hint must not break batching
                    pass
            if window_s > 0.0 and len(self._pending) < target_calls:
                deadline = time.monotonic() + window_s
                while len(self._pending) < target_calls:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cv.wait(timeout=remaining)
            first = self._pending.pop(0)
            group = [first]
            rest: List[_PendingCall] = []
            rows = first.rows
            for call in self._pending:
                if not call.fusible:
                    rest.append(call)
                elif (
                    call.spec == first.spec
                    and len(group) < self._max_batch
                    and rows + call.rows <= self._max_rows
                ):
                    group.append(call)
                    rows += call.rows
                else:
                    rest.append(call)
            self._pending = rest
            return group

    def _run_solos(self, group: List[_PendingCall]) -> None:
        with torch.inference_mode():
            for call in group:
                try:
                    call.result = self._orig_forward(*call.args, **call.kwargs)
                    self.stats["solo_calls"] += 1
                except BaseException as exc:  # noqa: BLE001 - isolate callers
                    call.error = exc

    def _run_group(self, group: List[_PendingCall]) -> None:
        try:
            if len(group) == 1:
                with torch.inference_mode():
                    group[0].result = self._orig_forward(
                        *group[0].args, **group[0].kwargs
                    )
                self.stats["solo_calls"] += 1
                return
            rows = [call.rows for call in group]
            try:
                fused_args = fuse_tree([call.args for call in group], rows)
                stripped_kwargs, shared_kwargs = _split_shared_kwargs(
                    [call.kwargs for call in group], rows
                )
                fused_kwargs = fuse_tree(stripped_kwargs, rows)
                if shared_kwargs:
                    fused_kwargs.update(shared_kwargs)
            except FusionError:
                logger.debug("HyperKernels fusion failed, falling back to solo calls")
                self.stats["fusion_errors"] += 1
                self._run_solos(group)
                return
            try:
                with torch.inference_mode():
                    fused_output = self._orig_forward(*fused_args, **fused_kwargs)
                parts = split_tree(fused_output, rows)
            except BaseException as exc:  # noqa: BLE001 - OOM/fallback handling
                if is_oom_error(exc):
                    logger.warning(
                        "HyperKernels fused forward ran out of memory; "
                        "retrying %d calls solo",
                        len(group),
                    )
                    self.stats["fusion_oom_fallbacks"] += 1
                    self._oom_until = time.monotonic() + 2.0
                    del fused_args, fused_kwargs
                    try:
                        if hasattr(torch, "cuda") and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
                    self._run_solos(group)
                    return
                if isinstance(exc, Exception):
                    logger.debug(
                        "HyperKernels fused forward failed (%s); "
                        "falling back to solo calls",
                        exc,
                    )
                    self.stats["fusion_errors"] += 1
                    self._run_solos(group)
                    return
                raise
            for call, part in zip(group, parts):
                call.result = part
            total_rows = sum(call.rows for call in group)
            self.stats["fused_calls"] += 1
            self.stats["fused_rows"] += total_rows
            self.stats["max_group_rows"] = max(
                self.stats["max_group_rows"], total_rows
            )
        except BaseException as exc:  # noqa: BLE001 - propagate to all waiters
            for call in group:
                call.error = exc
        finally:
            for call in group:
                call.event.set()

    def _run(self) -> None:
        while True:
            group = self._collect()
            if not group:
                return
            self._run_group(group)


class ForwardCoalescer:
    """Installs a thread-local coalescing wrapper on a shared module forward.

    The wrapper only intercepts calls from worker threads that explicitly
    activated its TLS flag. Other callers (including the legacy serial path)
    continue using the original forward unchanged.
    """

    def __init__(self, module: torch.nn.Module, coordinator: BatchCoordinator):
        self._module = module
        self._coordinator = coordinator
        self._orig_forward = module.forward
        self._had_instance_forward = "forward" in getattr(module, "__dict__", {})
        self._orig_instance_forward = getattr(module, "__dict__", {}).get("forward")
        self._tls = threading.local()

    def install(self) -> None:
        orig_forward = self._orig_forward
        coordinator = self._coordinator
        tls = self._tls

        def coalesced_forward(*args, **kwargs):
            if getattr(tls, "active", False):
                return coordinator.submit(args, kwargs)
            return orig_forward(*args, **kwargs)

        self._module.forward = coalesced_forward

    def uninstall(self) -> None:
        if self._had_instance_forward:
            self._module.forward = self._orig_instance_forward
        else:
            try:
                delattr(self._module, "forward")
            except AttributeError:
                pass

    @property
    def tls(self) -> threading.local:
        return self._tls


def format_stats(stats: Dict[str, Any]) -> str:
    return (
        "HyperKernels: fused_calls={fused_calls} fused_rows={fused_rows} "
        "solo_calls={solo_calls} fusion_errors={fusion_errors} "
        "max_group_rows={max_group_rows}".format(**stats)
    )


def chunked(items: List[Any], size: int):
    iterator = iter(items)
    while True:
        chunk = list(itertools.islice(iterator, size))
        if not chunk:
            return
        yield chunk
