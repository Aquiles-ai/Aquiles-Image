import asyncio
import dataclasses
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import torch

from aquilesimage.hyperkernels import (
    BatchCoordinator,
    DiffusersBatchBackend,
    ForwardCoalescer,
    FusionError,
    HyperKernelsConfig,
    HyperKernelsEngine,
    HyperKernelsRequest,
    HyperKernelsScheduler,
    HyperKernelsUnavailable,
    LaunchCapabilities,
    StableDiffusion3Adapter,
    fuse_tree,
    split_tree,
)
from aquilesimage.hyperkernels.scheduler import HyperKernelsBackend
from aquilesimage.runtime.batch_inf import BatchPipeline


@dataclasses.dataclass
class _Output:
    value: Any
    nested: tuple


# ---------------------------------------------------------------------------
# Config and tree fusion
# ---------------------------------------------------------------------------
def test_config_parses_prefix_mapping_and_rejects_invalid_values():
    cfg = HyperKernelsConfig.from_mapping(
        {
            "hyperkernels": "true",
            "hyperkernels_max_num_seqs": "3",
            "hyperkernels_max_num_images": 6,
            "hyperkernels_max_num_pixels": "2000000",
            "hyperkernels_delay_ms": "5",
            "hyperkernels_fusion_window_ms": 1.5,
            "hyperkernels_coalesce_text_encoder": "off",
            "hyperkernels_embedding_cache_size": "0",
            "hyperkernels_vae_decode_overlap": "false",
        }
    )
    assert cfg.enabled is True
    assert cfg.max_num_seqs == 3
    assert cfg.max_num_images == 6
    assert cfg.max_num_pixels == 2_000_000
    assert cfg.delay_ms == 5.0
    assert cfg.fusion_window_ms == 1.5
    assert cfg.coalesce_text_encoder is False
    assert cfg.embedding_cache_size == 0
    assert cfg.vae_decode_overlap is False
    assert cfg.max_fused_rows == 12

    with pytest.raises(ValueError):
        HyperKernelsConfig(max_num_seqs=0)
    with pytest.raises(ValueError):
        HyperKernelsConfig(delay_ms=-1)
    with pytest.raises(ValueError):
        HyperKernelsConfig(enabled="maybe")
    with pytest.raises(ValueError):
        HyperKernelsConfig.from_mapping({"hyperkernels": "maybe"})


def test_fuse_and_split_nested_trees():
    args = [
        {"hidden": torch.ones(2, 3), "counts": (1, 2)},
        {"hidden": torch.zeros(1, 3), "counts": (1, 2)},
    ]
    rows = [2, 1]
    fused = fuse_tree(args, rows)
    assert torch.equal(
        fused["hidden"], torch.cat([args[0]["hidden"], args[1]["hidden"]], dim=0)
    )
    assert fused["counts"] == (1, 2)  # equal non-tensor values stay shared

    parts = split_tree(fused, rows)
    assert torch.equal(parts[0]["hidden"], args[0]["hidden"])
    assert torch.equal(parts[1]["hidden"], args[1]["hidden"])
    assert parts[0]["counts"] == (1, 2)
    assert parts[1]["counts"] == (1, 2)

    outputs = [
        _Output(value=torch.arange(2, dtype=torch.float32), nested=(None, "x")),
        _Output(value=torch.arange(2, dtype=torch.float32) + 10, nested=(None, "x")),
    ]
    fused_out = fuse_tree(outputs, [2, 2])
    out_parts = split_tree(fused_out, [2, 2])
    assert torch.equal(out_parts[0].value, outputs[0].value)
    assert torch.equal(out_parts[1].value, outputs[1].value)
    assert out_parts[0].nested == (None, "x")

    with pytest.raises(FusionError):
        fuse_tree([torch.ones(2, 3), torch.ones(2, 4)], [2, 2])
    with pytest.raises(FusionError):
        fuse_tree([{"a": 1}, {"b": 1}])
    with pytest.raises(FusionError):
        fuse_tree([{"a": 1}, {"a": 2}])


def test_split_tree_roundtrips_transformers_model_output():
    pytest.importorskip("transformers")
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    first = BaseModelOutputWithPooling(
        last_hidden_state=torch.ones(1, 2, 3), pooler_output=torch.ones(1, 3)
    )
    second = BaseModelOutputWithPooling(
        last_hidden_state=torch.full((1, 2, 3), 2.0),
        pooler_output=torch.full((1, 3), 2.0),
    )
    fused = fuse_tree([first, second], [1, 1])
    parts = split_tree(fused, [1, 1])
    assert torch.equal(parts[0].last_hidden_state, first.last_hidden_state)
    assert torch.equal(parts[1].last_hidden_state, second.last_hidden_state)
    assert torch.equal(parts[1][0], second.last_hidden_state)


def test_fuse_tree_splits_shared_position_kwargs_through_coordinator():
    class SharedPositionModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, hidden_states, position_ids=None):
            self.calls.append(tuple(hidden_states.shape))
            return hidden_states + position_ids

    module = SharedPositionModule()
    coordinator = BatchCoordinator(
        module.forward, window_ms=40.0, max_batch=4, max_rows=16
    )
    coalescer = ForwardCoalescer(module, coordinator)
    coalescer.install()
    position_ids = torch.arange(4, dtype=torch.float32).unsqueeze(0)
    inputs = [torch.full((2, 4), 1.0), torch.full((3, 4), 2.0)]
    results = [None, None]

    def worker(index):
        coalescer.tls.active = True
        try:
            results[index] = module(inputs[index], position_ids=position_ids)
        finally:
            coalescer.tls.active = False

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    coalescer.uninstall()
    coordinator.close()

    assert torch.allclose(results[0], inputs[0] + position_ids)
    assert torch.allclose(results[1], inputs[1] + position_ids)
    assert coordinator.stats["fused_calls"] == 1
    assert coordinator.stats["max_group_rows"] == 5
    assert module.calls == [(5, 4)]


def test_forward_coalescer_fuses_per_batch_input_ids_kwarg():
    class TextEncoderLike(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, input_ids, hidden_states):
            self.calls.append(tuple(input_ids.shape))
            return hidden_states + input_ids.float()

    module = TextEncoderLike()
    coordinator = BatchCoordinator(
        module.forward, window_ms=40.0, max_batch=4, max_rows=16
    )
    coalescer = ForwardCoalescer(module, coordinator)
    coalescer.install()
    inputs = [
        (torch.ones(1, 3, dtype=torch.long), torch.ones(1, 3)),
        (torch.full((1, 3), 2, dtype=torch.long), torch.ones(1, 3)),
    ]
    results = [None, None]

    def worker(index):
        coalescer.tls.active = True
        try:
            input_ids, hidden_states = inputs[index]
            results[index] = module(input_ids=input_ids, hidden_states=hidden_states)
        finally:
            coalescer.tls.active = False

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    coalescer.uninstall()
    coordinator.close()

    assert torch.allclose(results[0], torch.full((1, 3), 2.0))
    assert torch.allclose(results[1], torch.full((1, 3), 3.0))
    assert coordinator.stats["fused_calls"] == 1
    assert coordinator.stats["fusion_errors"] == 0
    assert module.calls == [(2, 3)]


def test_forward_coalescer_falls_back_to_solo_on_oom():
    class OOMWhenBatched(torch.nn.Module):
        def forward(self, hidden_states):
            if hidden_states.shape[0] > 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return hidden_states * 2

    module = OOMWhenBatched()
    coordinator = BatchCoordinator(
        module.forward, window_ms=40.0, max_batch=4, max_rows=16
    )
    coalescer = ForwardCoalescer(module, coordinator)
    coalescer.install()
    inputs = [torch.full((1, 3), 1.0), torch.full((1, 3), 3.0)]
    results = [None, None]

    def worker(index):
        coalescer.tls.active = True
        try:
            results[index] = module(inputs[index])
        finally:
            coalescer.tls.active = False

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    coalescer.uninstall()
    coordinator.close()

    assert torch.allclose(results[0], inputs[0] * 2)
    assert torch.allclose(results[1], inputs[1] * 2)
    assert coordinator.stats["fusion_oom_fallbacks"] == 1
    assert coordinator.stats["fused_calls"] == 0
    assert coordinator.stats["solo_calls"] == 2


# ---------------------------------------------------------------------------
# Fake diffusers pipeline for adapter/backend/scheduler/engine tests
# ---------------------------------------------------------------------------
class FakeTransformer(torch.nn.Module):
    def __init__(self, delay=0.0):
        super().__init__()
        self.delay = delay
        self.calls: List[int] = []
        self._lock = threading.Lock()

    def forward(
        self,
        hidden_states,
        timestep=None,
        encoder_hidden_states=None,
        pooled_projections=None,
        joint_attention_kwargs=None,
        return_dict=False,
        skip_layers=None,
    ):
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.calls.append(int(hidden_states.shape[0]))
        bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        if pooled_projections is not None:
            bias = bias + pooled_projections.mean(dim=-1).view(-1, 1, 1, 1)
        step = timestep.float().view(-1, 1, 1, 1)
        noise_pred = hidden_states * 0.5 + bias * 0.01 + step * 1e-4
        if return_dict:
            return SimpleNamespace(sample=noise_pred)
        return (noise_pred,)


class FakeVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def decode(self, latents, return_dict=False):
        result = latents * self.weight
        if return_dict:
            return SimpleNamespace(sample=result)
        return (result,)


class FakeScheduler:
    def __init__(self):
        self.step_calls = 0

    def step(self, noise_pred, timestep, latents):
        self.step_calls += 1
        return latents + 0.01 * noise_pred / float(timestep + 1)


class StableDiffusion3Pipeline:
    def __init__(self, transformer=None):
        self.transformer = transformer or FakeTransformer(delay=0.015)
        self.vae = FakeVAE()
        self.scheduler = FakeScheduler()
        self.text_encoder = None
        self.text_encoder_2 = None
        self.text_encoder_3 = None

    def set_progress_bar_config(self, disable=True):
        self._progress_disabled = disable

    def encode_prompt(
        self,
        prompt,
        prompt_2=None,
        prompt_3=None,
        device=None,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt=None,
        negative_prompt_2=None,
        negative_prompt_3=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        pooled_prompt_embeds=None,
        negative_pooled_prompt_embeds=None,
        clip_skip=None,
        max_sequence_length=256,
        lora_scale=None,
    ):
        code = float(sum(ord(c) for c in prompt) % 23) / 10.0
        rows = int(num_images_per_prompt)
        embeds = torch.full((rows, 4, 4), code)
        pooled = torch.full((rows, 2), code)
        if do_classifier_free_guidance:
            return (
                embeds,
                torch.zeros_like(embeds),
                pooled,
                torch.zeros_like(pooled),
            )
        return embeds, None, pooled, None

    def __call__(
        self,
        prompt=None,
        prompt_2=None,
        prompt_3=None,
        height=None,
        width=None,
        num_inference_steps=28,
        sigmas=None,
        guidance_scale=7.0,
        negative_prompt=None,
        negative_prompt_2=None,
        negative_prompt_3=None,
        num_images_per_prompt=1,
        generator=None,
        latents=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        pooled_prompt_embeds=None,
        negative_pooled_prompt_embeds=None,
        ip_adapter_image=None,
        ip_adapter_image_embeds=None,
        output_type="pil",
        return_dict=True,
        joint_attention_kwargs=None,
        clip_skip=None,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=256,
        skip_guidance_layers=None,
        skip_layer_guidance_scale=2.8,
        skip_layer_guidance_stop=0.2,
        skip_layer_guidance_start=0.01,
        mu=None,
    ):
        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        do_cfg = guidance_scale is not None and guidance_scale > 1
        (
            pos,
            neg,
            pos_pooled,
            neg_pooled,
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            prompt_3=prompt_3,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_cfg,
            negative_prompt=negative_prompt,
            clip_skip=clip_skip,
            max_sequence_length=max_sequence_length,
        )
        if do_cfg:
            encoder_hidden_states = torch.cat([neg, pos], dim=0)
            pooled = torch.cat([neg_pooled, pos_pooled], dim=0)
        else:
            encoder_hidden_states = pos
            pooled = pos_pooled

        if latents is None:
            generators = generator if isinstance(generator, list) else [generator]
            samples = []
            for item in generators:
                samples.append(
                    torch.randn(
                        (1, 4, max(1, height // 8), max(1, width // 8)),
                        generator=item,
                    )
                )
            latents = torch.cat(samples, dim=0)
        steps = list(range(int(num_inference_steps), 0, -1))
        for index, timestep in enumerate(steps):
            latent_model_input = (
                torch.cat([latents] * 2) if do_cfg else latents
            )
            step_tensor = torch.full(
                (latent_model_input.shape[0],), float(timestep)
            )
            noise_pred = self.transformer(
                hidden_states=latent_model_input,
                timestep=step_tensor,
                encoder_hidden_states=encoder_hidden_states,
                pooled_projections=pooled,
                joint_attention_kwargs=self._joint_attention_kwargs,
                return_dict=False,
            )[0]
            if do_cfg:
                uncond, cond = noise_pred.chunk(2)
                noise_pred = uncond + guidance_scale * (cond - uncond)
            latents = self.scheduler.step(noise_pred, timestep, latents)
            if callback_on_step_end is not None:
                callback_out = callback_on_step_end(
                    self, index, timestep, {"latents": latents}
                )
                latents = callback_out.pop("latents", latents)
        images = [latents[i] for i in range(latents.shape[0])]
        if return_dict:
            return SimpleNamespace(images=images)
        return (images,)


def _fake_engine(
    *,
    config: Optional[HyperKernelsConfig] = None,
    transformer=None,
    pipeline=None,
):
    pipeline = pipeline or StableDiffusion3Pipeline(transformer)
    adapter = StableDiffusion3Adapter()
    cfg = config or HyperKernelsConfig(
        max_num_seqs=2,
        max_num_images=4,
        max_num_pixels=8 * 1024 * 1024,
        fusion_window_ms=20.0,
        delay_ms=1.0,
        embedding_cache_size=8,
    )
    engine = HyperKernelsEngine(
        pipeline,
        adapter,
        cfg,
        launch=LaunchCapabilities(),
    )
    return pipeline, engine


def _make_request(loop, request_id="r1", **overrides):
    data = dict(
        request_id=request_id,
        prompt="a cat",
        n=1,
        height=64,
        width=64,
        num_inference_steps=3,
        seed=7,
        generate_kwargs={"guidance_scale": 4.0},
        future=loop.create_future(),
        loop=loop,
    )
    data.update(overrides)
    return HyperKernelsRequest(**data)


# ---------------------------------------------------------------------------
# Adapter validation
# ---------------------------------------------------------------------------
def test_backend_serializes_shared_tokenizer_calls():
    from aquilesimage.hyperkernels.backend import _LockedTokenizer

    class SharedTokenizer:
        model_max_length = 77

        def __init__(self):
            self._guard = threading.Lock()
            self.active = 0
            self.max_active = 0

        def __call__(self, value):
            with self._guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.03)
            with self._guard:
                self.active -= 1
            return value

        def batch_decode(self, value):
            return self(value)

    pipeline = StableDiffusion3Pipeline()
    tokenizer = SharedTokenizer()
    pipeline.tokenizer = tokenizer
    pipeline.tokenizer_2 = tokenizer
    backend = DiffusersBatchBackend(
        pipeline,
        HyperKernelsConfig(
            max_num_seqs=2,
            max_num_images=4,
            max_num_pixels=8 * 1024 * 1024,
            fusion_window_ms=5.0,
        ),
        StableDiffusion3Adapter(),
    )
    backend.prepare()
    try:
        clone = backend._copies.get_nowait()
        assert isinstance(clone.tokenizer, _LockedTokenizer)
        assert clone.tokenizer.model_max_length == 77
        results = [None, None]

        def worker(index, wrapped):
            results[index] = wrapped.batch_decode(f"p{index}")

        threads = [
            threading.Thread(target=worker, args=(0, clone.tokenizer)),
            threading.Thread(target=worker, args=(1, clone.tokenizer_2)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert results == ["p0", "p1"]
        assert tokenizer.max_active == 1
        assert results and clone.tokenizer("direct") == "direct"
    finally:
        backend.close()


def test_sd3_adapter_validation_and_launch_capabilities():
    adapter = StableDiffusion3Adapter()
    pipeline = StableDiffusion3Pipeline()
    assert adapter.validate(pipeline, LaunchCapabilities()) is None
    assert "cpu_offload" in adapter.validate(
        pipeline, LaunchCapabilities(cpu_offload=True)
    )
    assert "LoRA" in adapter.validate(pipeline, LaunchCapabilities(load_lora=True))
    assert "distributed" in adapter.validate(
        pipeline, LaunchCapabilities(dist_inf=True)
    )

    pipeline.transformer._orig_mod = pipeline.transformer
    assert "compiled" in adapter.validate(pipeline, LaunchCapabilities())
    del pipeline.transformer._orig_mod

    pipeline.transformer.config = SimpleNamespace(quantization_config={"quant_method": "bnb"})
    assert "quantized" in adapter.validate(pipeline, LaunchCapabilities())
    del pipeline.transformer.config

    def no_loaded_adapters():
        raise ValueError("No adapter loaded. Please load an adapter first.")

    pipeline.transformer.active_adapters = no_loaded_adapters
    assert adapter.validate(pipeline, LaunchCapabilities()) is None
    del pipeline.transformer.active_adapters

    pipeline.transformer.active_adapters = lambda: ["default"]
    assert "PEFT" in adapter.validate(pipeline, LaunchCapabilities())
    del pipeline.transformer.active_adapters

    pipeline.transformer.peft_config = {"default": object()}
    assert "PEFT" in adapter.validate(pipeline, LaunchCapabilities())
    del pipeline.transformer.peft_config

    class CustomSD3(StableDiffusion3Pipeline):
        pass

    assert "not supported" in adapter.validate(CustomSD3(), LaunchCapabilities())


def test_sd3_request_eligibility_and_engine_accepts_fallbacks():
    _, engine = _fake_engine()
    engine.start()
    try:
        assert (
            engine.accepts_result(
                prompt="hello",
                height=64,
                width=64,
                num_inference_steps=2,
                num_images_per_prompt=1,
                seed=1,
                generate_kwargs={"guidance_scale": 4.0, "output_type": "pil"},
            )
            is None
        )
        assert "image-to-image" in engine.accepts_result(
            prompt="hello", image=object()
        )
        assert "multi-prompt" in engine.accepts_result(prompt=["a", "b"])
        assert "max_num_images" in engine.accepts_result(
            prompt="hello", num_images_per_prompt=5
        )
        assert "callback_on_step_end" in engine.accepts_result(
            prompt="hello",
            generate_kwargs={"callback_on_step_end": lambda *a: None},
        )
        assert "output_type" in engine.accepts_result(
            prompt="hello", generate_kwargs={"output_type": "latent"}
        )
        assert "loras" in engine.accepts_result(
            prompt="hello", generate_kwargs={"loras": ["x"]}
        )
        assert "not accepted" in engine.accepts_result(
            prompt="hello", generate_kwargs={"unknown_option": 1}
        )
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# Engine end-to-end on CPU fake pipeline
# ---------------------------------------------------------------------------
def test_engine_runs_request_and_matches_serial_batch_one():
    transformer = FakeTransformer(delay=0.0)
    pipeline, engine = _fake_engine(transformer=transformer)
    engine.start()
    try:
        result = asyncio.run(
            engine.submit(
                prompt="a red fox",
                height=64,
                width=64,
                num_inference_steps=3,
                num_images_per_prompt=1,
                seed=1234,
                generate_kwargs={"guidance_scale": 4.0},
            )
        )
        assert len(result) == 1
        assert isinstance(result[0], torch.Tensor)

        reference = StableDiffusion3Pipeline(transformer=FakeTransformer(delay=0.0))
        generator = [torch.Generator(device=reference._execution_device if hasattr(reference, "_execution_device") else torch.device("cpu"))]
        generator[0].manual_seed(1234)
        ref_out = reference(
            prompt="a red fox",
            height=64,
            width=64,
            num_inference_steps=3,
            num_images_per_prompt=1,
            generator=generator,
            guidance_scale=4.0,
            return_dict=True,
        )
        assert torch.allclose(result[0], ref_out.images[0])
    finally:
        engine.stop()


def test_engine_coalesces_concurrent_denoiser_calls_and_serves_all():
    transformer = FakeTransformer(delay=0.02)
    pipeline, engine = _fake_engine(transformer=transformer)
    engine.start()
    try:
        async def run_all():
            coroutines = [
                engine.submit(
                    prompt=f"prompt-{index}",
                    height=64,
                    width=64,
                    num_inference_steps=3,
                    num_images_per_prompt=1,
                    seed=index,
                    generate_kwargs={"guidance_scale": 4.0},
                )
                for index in range(3)
            ]
            return await asyncio.gather(*coroutines)

        results = asyncio.run(run_all())
        assert len(results) == 3
        assert all(len(item) == 1 for item in results)
        stats = engine.stats()
        denoise = stats["fusion"]["denoise"]
        assert stats["completed"] == 3
        assert denoise["fused_calls"] >= 1
        assert denoise["max_group_rows"] >= 4
        assert stats["fusion"]["embedding_cache"]["misses"] >= 1
    finally:
        engine.stop()


def test_engine_respects_image_and_seq_budgets():
    transformer = FakeTransformer(delay=0.015)
    config = HyperKernelsConfig(
        max_num_seqs=3,
        max_num_images=2,
        max_num_pixels=8 * 1024 * 1024,
        fusion_window_ms=1.0,
        delay_ms=1.0,
        embedding_cache_size=0,
    )
    pipeline, engine = _fake_engine(config=config, transformer=transformer)
    engine.start()
    try:
        async def run_all():
            return await asyncio.gather(
                *[
                    engine.submit(
                        prompt=f"budget-{index}",
                        height=64,
                        width=64,
                        num_inference_steps=2,
                        num_images_per_prompt=1,
                        seed=index,
                        generate_kwargs={"guidance_scale": 4.0},
                    )
                    for index in range(4)
                ]
            )

        results = asyncio.run(run_all())
        assert len(results) == 4
        stats = engine.stats()
        assert stats["completed"] == 4
        assert stats["max_active"] <= 2
    finally:
        engine.stop()


def test_engine_cancellation_reaches_worker_and_updates_stats():
    transformer = FakeTransformer(delay=0.01)
    pipeline, engine = _fake_engine(
        config=HyperKernelsConfig(
            max_num_seqs=2,
            max_num_images=4,
            max_num_pixels=8 * 1024 * 1024,
            fusion_window_ms=1.0,
            delay_ms=0.0,
            embedding_cache_size=0,
        ),
        transformer=transformer,
    )
    engine.start()
    try:
        async def run_and_cancel():
            task = asyncio.create_task(
                engine.submit(
                    prompt="slow cat",
                    height=64,
                    width=64,
                    num_inference_steps=80,
                    num_images_per_prompt=1,
                    seed=1,
                    generate_kwargs={"guidance_scale": 4.0},
                )
            )
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            for _ in range(100):
                stats = engine.stats()
                if stats.get("cancelled", 0) >= 1:
                    break
                await asyncio.sleep(0.02)
            return engine.stats()

        stats = asyncio.run(run_and_cancel())
        assert stats["cancelled"] == 1
        assert stats["active"] == 0
    finally:
        engine.stop()


class _FailingOOMBackend(HyperKernelsBackend):
    max_rows = 8

    def __init__(self):
        self.closed = False
        self.prepared = False

    def prepare(self):
        self.prepared = True

    def close(self):
        self.closed = True

    def run(self, request):
        raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")


def test_scheduler_oom_backoff_and_shutdown():
    async def run():
        loop = asyncio.get_running_loop()
        backend = _FailingOOMBackend()
        config = HyperKernelsConfig(
            max_num_seqs=4,
            max_num_images=4,
            max_num_pixels=8 * 1024 * 1024,
            delay_ms=0.0,
        )
        scheduler = HyperKernelsScheduler(config, backend)
        scheduler.start()
        request = _make_request(loop, request_id="oom")
        with pytest.raises(RuntimeError, match="out of memory"):
            await scheduler.submit(request)
        stats = scheduler.describe_stats()
        assert stats["oom_backoffs"] == 1
        assert stats["max_num_seqs_current"] == 2
        scheduler.shutdown(timeout=2.0)
        assert backend.prepared is True
        assert backend.closed is True
        assert scheduler.started is False

    asyncio.run(run())


def test_scheduler_cancels_queued_request_and_completes_active():
    class BlockingBackend(HyperKernelsBackend):
        max_rows = 8

        def __init__(self):
            self.started_event = threading.Event()
            self.release_event = threading.Event()
            self.runs = []

        def prepare(self):
            pass

        def close(self):
            pass

        def run(self, request):
            self.runs.append(request.request_id)
            if request.request_id == "first":
                self.started_event.set()
                self.release_event.wait(timeout=2.0)
            return ["done:" + request.request_id]

    async def run():
        loop = asyncio.get_running_loop()
        backend = BlockingBackend()
        config = HyperKernelsConfig(
            max_num_seqs=1,
            max_num_images=2,
            max_num_pixels=8 * 1024 * 1024,
            delay_ms=0.0,
        )
        scheduler = HyperKernelsScheduler(config, backend)
        scheduler.start()
        first = _make_request(loop, request_id="first")
        second = _make_request(loop, request_id="second")
        first_task = asyncio.create_task(scheduler.submit(first))
        while not backend.started_event.is_set():
            await asyncio.sleep(0.005)
        second_task = asyncio.create_task(scheduler.submit(second))
        await asyncio.sleep(0.02)
        second_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second_task
        backend.release_event.set()
        assert await first_task == ["done:first"]
        for _ in range(50):
            if scheduler.describe_stats()["cancelled"] >= 1:
                break
            await asyncio.sleep(0.01)
        stats = scheduler.describe_stats()
        assert stats["completed"] == 1
        assert stats["cancelled"] == 1
        assert backend.runs == ["first"]
        scheduler.shutdown(timeout=2.0)

    asyncio.run(run())


def test_engine_start_requires_supported_pipeline():
    class OtherPipeline:
        pass

    engine = HyperKernelsEngine(
        OtherPipeline(),
        StableDiffusion3Adapter(),
        HyperKernelsConfig(),
        launch=LaunchCapabilities(),
    )
    assert engine.available is False
    with pytest.raises(HyperKernelsUnavailable):
        engine.start()


def test_batch_pipeline_routes_to_engine_and_falls_back_when_ineligible():
    class FakeEngine:
        def __init__(self):
            self.execution_gate = threading.RLock()
            self.started = False
            self.stopped = False
            self.calls = []
            self.submitted = 0

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def accepts_result(self, **kwargs):
            if kwargs.get("image") is not None:
                return "image-to-image"
            return None

        def stats(self):
            return {"completed": self.submitted}

        def stats_text(self):
            return "\nHyperKernels fake"

        async def submit(self, **kwargs):
            self.calls.append(kwargs)
            await asyncio.sleep(0.01)
            n = int(kwargs["num_images_per_prompt"])
            self.submitted += n
            return [f"hk-image-{i}" for i in range(n)]

    class LegacyPipeline:
        def __call__(self, prompt, **kwargs):
            n = kwargs.get("num_images_per_prompt", 1)
            return SimpleNamespace(
                images=[f"legacy:{p}:{kwargs['num_inference_steps']}" for p in prompt for _ in range(n)]
            )

    async def run():
        engine = FakeEngine()
        bp = BatchPipeline(
            request_scoped_pipeline=LegacyPipeline(),
            max_batch_size=2,
            batch_timeout=0.01,
            worker_sleep=0.001,
            hyperkernels_engine=engine,
        )
        await bp.start()
        try:
            single = await bp.submit(
                prompt="hello",
                height=64,
                width=64,
                num_inference_steps=2,
                device="cpu",
                num_images_per_prompt=1,
                seed=1,
                guidance_scale=4.0,
            )
            assert single == "hk-image-0"
            multiple = await bp.submit(
                prompt="hello",
                height=64,
                width=64,
                num_inference_steps=2,
                device="cpu",
                num_images_per_prompt=2,
                seed=1,
                guidance_scale=4.0,
            )
            assert multiple == ["hk-image-0", "hk-image-1"]
            assert engine.started is True
            assert len(engine.calls) == 2

            fallback = await bp.submit(
                prompt="edit",
                image=object(),
                height=64,
                width=64,
                num_inference_steps=2,
                device="cpu",
                num_images_per_prompt=1,
                timeout=2.0,
            )
            assert fallback.startswith("legacy:edit:")
            stats = await bp.get_stats()
            assert stats["hyperkernels"]["completed"] == 3
        finally:
            await bp.stop()
        assert engine.stopped is True

    asyncio.run(run())


def test_engine_missing_adapter_still_legacy_compatible():
    # BatchPipeline without an engine keeps the original attributes untouched.
    bp = BatchPipeline(request_scoped_pipeline=lambda **kwargs: None)
    assert bp.hyperkernels is None
    assert "Total Requests" in bp.get_stats_text()
