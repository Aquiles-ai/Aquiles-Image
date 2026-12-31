from __future__ import annotations

import collections
import copy
import itertools
import logging
import queue
import threading
from typing import Any, Dict, List, Optional

import torch

from .adapter import DiffusersBatchAdapter
from .config import HyperKernelsConfig
from .errors import HyperKernelsRequestCancelled
from .fusion import BatchCoordinator, ForwardCoalescer
from .request import HyperKernelsRequest
from .scheduler import HyperKernelsBackend

logger = logging.getLogger(__name__)

_UNCACHEABLE = object()
_CACHE_MISS = object()
_MAX_EMBEDDING_ENTRY_BYTES = 64 * 1024 * 1024
_MAX_EMBEDDING_CACHE_BYTES = 256 * 1024 * 1024
_TOKENIZER_ATTRS = ("tokenizer", "tokenizer_2", "tokenizer_3")


class _LockedTokenizer:
    """Serializes access to a tokenizer shared by concurrent worker threads.

    Fast tokenizers in transformers hold a mutable Rust state and raise
    ``RuntimeError: Already borrowed`` when two prompts are tokenized at the
    same time. Encoding the tokenizer call does not touch the model forward,
    which keeps coalescing intact.
    """

    def __init__(self, tokenizer: Any, lock: threading.Lock):
        self._tokenizer = tokenizer
        self._lock = lock

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._tokenizer(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._tokenizer, name)
        if callable(attr):
            def locked(*args: Any, **kwargs: Any) -> Any:
                with self._lock:
                    return attr(*args, **kwargs)

            return locked
        return attr


def _hashable_key(obj: Any) -> Any:
    if isinstance(obj, (torch.device, torch.dtype)):
        return ("torch", repr(obj))
    if isinstance(obj, (torch.Tensor, torch.Generator)):
        return _UNCACHEABLE
    if callable(obj):
        return _UNCACHEABLE
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, (list, tuple)):
        items = tuple(_hashable_key(item) for item in obj)
        if any(item is _UNCACHEABLE for item in items):
            return _UNCACHEABLE
        return (type(obj).__name__, items)
    if isinstance(obj, dict):
        pairs = []
        for key in sorted(obj, key=repr):
            value = _hashable_key(obj[key])
            if value is _UNCACHEABLE:
                return _UNCACHEABLE
            pairs.append((repr(key), value))
        return ("dict", tuple(pairs))
    return _UNCACHEABLE


def _tree_bytes(obj: Any) -> int:
    if isinstance(obj, torch.Tensor):
        return int(obj.numel()) * obj.element_size()
    if isinstance(obj, (list, tuple)):
        return sum(_tree_bytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(_tree_bytes(value) for value in obj.values())
    return 0


def _cacheable_output(obj: Any) -> bool:
    if isinstance(obj, (torch.Tensor, type(None), bool, int, float, str, bytes)):
        return True
    if isinstance(obj, (list, tuple)):
        return all(_cacheable_output(item) for item in obj)
    if isinstance(obj, dict):
        return all(_cacheable_output(item) for item in obj.values())
    return False


class _EmbeddingCache:
    """Small thread-safe LRU cache for prompt embeddings."""

    def __init__(self, max_entries: int):
        self.max_entries = max(0, int(max_entries))
        self._entries: "collections.OrderedDict[Any, Any]" = collections.OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Any) -> Any:
        if key is None or self.max_entries <= 0:
            return _CACHE_MISS
        with self._lock:
            value = self._entries.get(key, _CACHE_MISS)
            if value is _CACHE_MISS:
                self.misses += 1
                return _CACHE_MISS
            self._entries.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: Any, value: Any) -> None:
        if key is None or self.max_entries <= 0:
            return
        size = _tree_bytes(value)
        if size <= 0 or size > _MAX_EMBEDDING_ENTRY_BYTES:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= _tree_bytes(previous)
            self._entries[key] = value
            self._bytes += size
            while self._entries and (
                len(self._entries) > self.max_entries
                or self._bytes > _MAX_EMBEDDING_CACHE_BYTES
            ):
                _, old_value = self._entries.popitem(last=False)
                self._bytes -= _tree_bytes(old_value)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "entries": len(self._entries),
                "bytes": self._bytes,
                "evictions": self.evictions,
            }


class _VAEDecodeWrapper:
    def __init__(self, module: Any, lock: threading.Lock, stream: Optional[Any]):
        self._module = module
        self._lock = lock
        self._stream = stream
        self._orig_decode = module.decode
        self._had_instance_decode = "decode" in getattr(module, "__dict__", {})
        self._orig_instance_decode = getattr(module, "__dict__", {}).get("decode")
        use_stream = stream is not None
        if use_stream:
            try:
                parameter = next(module.parameters(), None)
            except (AttributeError, TypeError, StopIteration):
                parameter = None
            use_stream = parameter is None or parameter.device.type == "cuda"
        self._use_stream = use_stream

    def install(self) -> None:
        orig_decode = self._orig_decode
        lock = self._lock
        stream = self._stream
        use_stream = self._use_stream

        def overlapped_decode(*args: Any, **kwargs: Any) -> Any:
            with lock:
                if not use_stream:
                    return orig_decode(*args, **kwargs)
                assert stream is not None
                current = torch.cuda.current_stream()
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    result = orig_decode(*args, **kwargs)
                    done = torch.cuda.Event()
                    done.record()
                current.wait_event(done)
                return result

        self._module.decode = overlapped_decode

    def uninstall(self) -> None:
        if self._had_instance_decode:
            self._module.decode = self._orig_instance_decode
        else:
            try:
                del self._module.decode
            except AttributeError:
                pass


class DiffusersBatchBackend(HyperKernelsBackend):
    """Runs unmodified diffusers pipeline calls on worker threads.

    Per-request pipeline copies share weights/components but own their scheduler
    state; the denoiser forward wrapper coalesces concurrent step calls.
    """

    def __init__(
        self,
        pipeline: Any,
        config: HyperKernelsConfig,
        adapter: DiffusersBatchAdapter,
    ):
        self._pipeline = pipeline
        self._config = config
        self._adapter = adapter
        self.max_rows = config.max_fused_rows
        self._denoiser = adapter.denoiser_module(pipeline)
        if self._denoiser is None:
            raise ValueError("pipeline has no batchable denoiser module")
        self._coordinator: Optional[BatchCoordinator] = None
        self._forward: Optional[ForwardCoalescer] = None
        self._text_forwards: List[ForwardCoalescer] = []
        self._text_coordinators: List[BatchCoordinator] = []
        self._text_attrs: List[str] = []
        self._embedding_cache = _EmbeddingCache(config.embedding_cache_size)
        self._copies: "queue.Queue[Any]" = queue.Queue()
        self._vae_lock = threading.Lock()
        self._vae_wrappers: List[_VAEDecodeWrapper] = []
        self._decode_stream: Optional[Any] = None
        self._active_requests = 0
        self.pool_size = config.max_num_seqs
        self._prepared = False

    def set_active_requests(self, count: int) -> None:
        """Scheduler hint used to skip the fusion window for solo requests."""

        self._active_requests = count

    @property
    def coordinator_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        if self._coordinator is not None:
            stats["denoise"] = dict(self._coordinator.stats)
        for attr, coordinator in zip(self._text_attrs, self._text_coordinators):
            stats[f"text.{attr}"] = dict(coordinator.stats)
        stats["embedding_cache"] = self._embedding_cache.stats()
        return stats

    # -- HyperKernelsBackend ---------------------------------------------
    def prepare(self) -> None:
        if self._prepared:
            return
        denoiser = self._denoiser
        assert denoiser is not None
        self._coordinator = BatchCoordinator(
            denoiser.forward,
            window_ms=self._config.fusion_window_ms,
            max_batch=self._config.max_num_seqs,
            max_rows=self.max_rows,
            active_provider=lambda: self._active_requests,
        )
        self._forward = ForwardCoalescer(denoiser, self._coordinator)
        self._forward.install()

        scheduler = self._pipeline.scheduler
        clones = []
        tokenizer_locks: Dict[int, threading.Lock] = {}
        self.pool_size = max(1, int(self._config.max_num_seqs))
        for _ in range(self.pool_size):
            clone = copy.copy(self._pipeline)
            clone.scheduler = copy.deepcopy(scheduler)
            for attr in _TOKENIZER_ATTRS:
                tokenizer = getattr(clone, attr, None)
                if tokenizer is None or isinstance(tokenizer, _LockedTokenizer):
                    continue
                lock = tokenizer_locks.setdefault(id(tokenizer), threading.Lock())
                setattr(clone, attr, _LockedTokenizer(tokenizer, lock))
            try:
                clone.set_progress_bar_config(disable=True)
            except Exception:  # noqa: BLE001 - optional diffusers API
                pass
            clones.append(clone)

        if self._config.vae_decode_overlap and torch.cuda.is_available():
            self._decode_stream = torch.cuda.Stream()
        vae = getattr(self._pipeline, "vae", None)
        if self._adapter.supports_vae_decode and isinstance(vae, torch.nn.Module):
            wrapper = _VAEDecodeWrapper(vae, self._vae_lock, self._decode_stream)
            wrapper.install()
            self._vae_wrappers.append(wrapper)

        if self._config.coalesce_text_encoder and self._adapter.supports_text_coalescing:
            self._install_text_encoder_coalescers()
        if (
            self._config.embedding_cache_size > 0
            and self._adapter.supports_embedding_cache
        ):
            for clone in clones:
                encode_prompt = getattr(clone, "encode_prompt", None)
                if callable(encode_prompt):
                    clone.encode_prompt = self._make_cached_encode_prompt(encode_prompt)
        for clone in clones:
            self._copies.put(clone)
        self._prepared = True
        logger.debug(
            "Prepared HyperKernels diffusers backend: adapter=%s copies=%d "
            "text_encoders=%s embedding_cache=%d",
            self._adapter.name,
            self.pool_size,
            self._text_attrs,
            self._config.embedding_cache_size,
        )

    def _install_text_encoder_coalescers(self) -> None:
        window_ms = self._config.text_fusion_window_ms
        max_rows = min(self._config.max_fused_rows, 8)
        for attr, module in self._adapter.text_encoder_modules(self._pipeline):
            coordinator = BatchCoordinator(
                module.forward,
                window_ms=window_ms,
                max_batch=self._config.max_num_seqs,
                max_rows=max_rows,
                active_provider=lambda: self._active_requests,
            )
            forward = ForwardCoalescer(module, coordinator)
            forward.install()
            self._text_attrs.append(attr)
            self._text_coordinators.append(coordinator)
            self._text_forwards.append(forward)

    def _make_cached_encode_prompt(self, encode_prompt: Any):
        cache = self._embedding_cache

        def cached_encode_prompt(*args: Any, **kwargs: Any) -> Any:
            arg_keys = [_hashable_key(arg) for arg in args]
            kwarg_keys = [
                (repr(name), _hashable_key(kwargs[name]))
                for name in sorted(kwargs, key=repr)
            ]
            if any(item is _UNCACHEABLE for item in arg_keys) or any(
                value is _UNCACHEABLE for _, value in kwarg_keys
            ):
                return encode_prompt(*args, **kwargs)
            key = (tuple(arg_keys), tuple(kwarg_keys))
            hit = cache.get(key)
            if hit is not _CACHE_MISS:
                return hit
            result = encode_prompt(*args, **kwargs)
            if _cacheable_output(result):
                cache.put(key, result)
            return result

        return cached_encode_prompt

    def close(self) -> None:
        if self._forward is not None:
            self._forward.uninstall()
            self._forward = None
        if self._coordinator is not None:
            self._coordinator.close()
            self._coordinator = None
        for forward in self._text_forwards:
            forward.uninstall()
        self._text_forwards = []
        for coordinator in self._text_coordinators:
            coordinator.close()
        self._text_coordinators = []
        self._text_attrs = []
        for wrapper in self._vae_wrappers:
            wrapper.uninstall()
        self._vae_wrappers = []
        self._decode_stream = None
        self._embedding_cache.clear()
        self._active_requests = 0
        while True:
            try:
                self._copies.get_nowait()
            except queue.Empty:
                break
        self._prepared = False
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def run(self, request: HyperKernelsRequest) -> List[Any]:
        assert self._forward is not None
        if request.cancel_event.is_set():
            raise HyperKernelsRequestCancelled()
        pipeline = self._copies.get()
        if request.cancel_event.is_set():
            self._copies.put(pipeline)
            raise HyperKernelsRequestCancelled()
        forwards = [self._forward, *self._text_forwards]
        for forward in forwards:
            forward.tls.active = True
        try:
            call_kwargs = self._adapter.build_call_kwargs(pipeline, request)
            with torch.inference_mode():
                output = pipeline(**call_kwargs)
            images = list(getattr(output, "images", output))
            if images and isinstance(images[0], (list, tuple)):
                images = list(itertools.chain.from_iterable(images))
            return images
        finally:
            for forward in forwards:
                forward.tls.active = False
            self._copies.put(pipeline)
