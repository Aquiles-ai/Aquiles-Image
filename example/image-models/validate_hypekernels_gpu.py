"""GPU smoke/benchmark for HypeKernels + SD3.5 Medium in Modal."""

import os
import subprocess
import sys
import time

import modal

BRANCH = "feature-the-continuous-batching-engine-is-being-added"
REPO_URL = "https://github.com/Aquiles-ai/Aquiles-Image.git"
MODEL_NAME = "stabilityai/stable-diffusion-3.5-medium"

aquiles_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "build-essential")
    .entrypoint([])
    .run_commands(
        "python -m pip install --upgrade pip",
        "python -m pip install --upgrade setuptools wheel",
    )
    .uv_pip_install(
        "torch==2.11",
        "git+https://github.com/huggingface/diffusers.git",
        "transformers==5.14.1",
        f"git+{REPO_URL}@{BRANCH}",
        "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.4/flash_attn-2.8.3+cu130torch2.11-cp312-cp312-linux_x86_64.whl",
        "kernels",
        "rich",
    )
    .run_commands(
        f"git clone --depth 1 --branch {BRANCH} --single-branch {REPO_URL} /workspace"
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": "/workspace"})
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
aquiles_config_vol = modal.Volume.from_name("aquiles-cache", create_if_missing=True)

app = modal.App("hypekernels-gpu-validation")


@app.function(
    image=aquiles_image,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    gpu="L40S:1",
    timeout=900,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.local/share": aquiles_config_vol,
    },
)
def run_gpu_validation():
    subprocess.run(
        ["git", "-C", "/workspace", "fetch", "--depth", "1", "origin", BRANCH],
        check=True,
    )
    subprocess.run(
        ["git", "-C", "/workspace", "reset", "--hard", "FETCH_HEAD"],
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", "/workspace", "rev-parse", "HEAD"], text=True
    ).strip()
    print(f"Validation commit: {commit}")

    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    import asyncio
    import gc
    import json

    import numpy as np
    import torch
    from PIL import Image

    from aquilesimage.hypekernels import (
        HypeKernelsConfig,
        HypeKernelsEngine,
        LaunchCapabilities,
    )
    from aquilesimage.pipelines.image.stable_diff_3_5.stable_diffusion_3_5 import (
        PipelineSD3,
    )
    from aquilesimage.runtime.batch_inf import BatchPipeline

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    wrapper = PipelineSD3(model_path=MODEL_NAME)
    wrapper.start()
    load_s = time.perf_counter() - started
    pipeline = wrapper.pipeline
    print(
        f"Loaded in {load_s:.2f}s device={pipeline._execution_device} "
        f"dtype={pipeline.transformer.dtype}"
    )

    adapter = wrapper.hypekernels_adapter()
    hconf = HypeKernelsConfig(
        enabled=True,
        max_num_seqs=2,
        max_num_images=4,
        max_num_pixels=4 * 1024 * 1024,
        delay_ms=20.0,
        fusion_window_ms=100.0,
        text_fusion_window_ms=100.0,
        coalesce_text_encoder=True,
        embedding_cache_size=8,
        vae_decode_overlap=True,
    )
    launch = LaunchCapabilities(
        cpu_offload=False, load_lora=False, dist_inf=False, mode="eager"
    )
    engine = HypeKernelsEngine(pipeline, adapter, hconf, launch=launch)
    assert engine.available, f"engine unavailable: {engine.unavailable_reason}"

    height = width = 512
    steps = 4
    guidance = 4.0
    prompt_a = "a red fox sitting in a snowy forest, soft daylight"
    prompt_b = "a blue ceramic teapot on a wooden table, studio photo"
    prompt_c = "an orange sailboat on a calm lake at sunset, wide shot"
    seed = 1234

    def as_array(image) -> np.ndarray:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    def mean_abs(left, right) -> float:
        return float(np.mean(np.abs(as_array(left) - as_array(right))))

    async def exercise():
        results = {}
        legacy_bp = BatchPipeline(
            request_scoped_pipeline=pipeline,
            max_batch_size=1,
            batch_timeout=0.01,
            worker_sleep=0.001,
        )
        await legacy_bp.start()
        try:
            started = time.perf_counter()
            legacy_ref = await legacy_bp.submit(
                prompt=prompt_a,
                height=height,
                width=width,
                num_inference_steps=steps,
                device="cuda",
                timeout=300.0,
                num_images_per_prompt=1,
                seed=seed,
                guidance_scale=guidance,
            )
            results["legacy_single_s"] = round(time.perf_counter() - started, 3)
        finally:
            await legacy_bp.stop()
        torch.cuda.synchronize()
        assert isinstance(legacy_ref, Image.Image), type(legacy_ref)
        results["legacy_image_size"] = list(legacy_ref.size)
        gc.collect()

        bp = BatchPipeline(
            request_scoped_pipeline=pipeline,
            max_batch_size=2,
            batch_timeout=0.01,
            worker_sleep=0.001,
            hypekernels_engine=engine,
        )
        await bp.start()
        assert engine.started is True
        try:
            started = time.perf_counter()
            hk_single = await bp.submit(
                prompt=prompt_a,
                height=height,
                width=width,
                num_inference_steps=steps,
                device="cuda",
                timeout=300.0,
                num_images_per_prompt=1,
                seed=seed,
                guidance_scale=guidance,
            )
            results["hk_single_s"] = round(time.perf_counter() - started, 3)
            assert isinstance(hk_single, Image.Image), type(hk_single)
            results["hk_single_vs_legacy_mean_abs"] = mean_abs(hk_single, legacy_ref)

            started = time.perf_counter()
            hk_b, hk_c = await asyncio.gather(
                bp.submit(
                    prompt=prompt_b,
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    device="cuda",
                    timeout=300.0,
                    num_images_per_prompt=1,
                    seed=seed + 1,
                    guidance_scale=guidance,
                ),
                bp.submit(
                    prompt=prompt_c,
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    device="cuda",
                    timeout=300.0,
                    num_images_per_prompt=1,
                    seed=seed + 2,
                    guidance_scale=guidance,
                ),
            )
            results["hk_concurrent_2_s"] = round(time.perf_counter() - started, 3)
            assert isinstance(hk_b, Image.Image), type(hk_b)
            assert isinstance(hk_c, Image.Image), type(hk_c)
            results["hk_concurrent_bc_mean_abs"] = mean_abs(hk_b, hk_c)
            results["stats_after_concurrent"] = engine.stats()

            started = time.perf_counter()
            hk_repeat = await bp.submit(
                prompt=prompt_b,
                height=height,
                width=width,
                num_inference_steps=steps,
                device="cuda",
                timeout=300.0,
                num_images_per_prompt=1,
                seed=seed + 1,
                guidance_scale=guidance,
            )
            results["hk_repeat_s"] = round(time.perf_counter() - started, 3)
            results["hk_repeat_vs_concurrent_mean_abs"] = mean_abs(hk_repeat, hk_b)
            assert results["hk_repeat_vs_concurrent_mean_abs"] < 0.02, results

            started = time.perf_counter()
            hk_multi = await bp.submit(
                prompt=prompt_b,
                height=height,
                width=width,
                num_inference_steps=2,
                device="cuda",
                timeout=300.0,
                num_images_per_prompt=2,
                seed=99,
                guidance_scale=guidance,
            )
            results["hk_n2_s"] = round(time.perf_counter() - started, 3)
            assert isinstance(hk_multi, list), type(hk_multi)
            assert len(hk_multi) == 2, len(hk_multi)
            assert all(isinstance(item, Image.Image) for item in hk_multi)
            results["hk_n2_sizes"] = [list(item.size) for item in hk_multi]

            started = time.perf_counter()
            legacy_pt = await bp.submit(
                prompt=prompt_a,
                height=height,
                width=width,
                num_inference_steps=1,
                device="cuda",
                timeout=300.0,
                num_images_per_prompt=1,
                seed=7,
                guidance_scale=guidance,
                output_type="pt",
            )
            results["legacy_fallback_s"] = round(time.perf_counter() - started, 3)
            results["legacy_fallback_type"] = type(legacy_pt).__name__
            assert isinstance(legacy_pt, torch.Tensor), type(legacy_pt)
            results["batch_pipeline_stats"] = await bp.get_stats()
        finally:
            await bp.stop()
        results["stats_after_stop"] = engine.stats()
        return results

    results = asyncio.run(exercise())
    torch.cuda.synchronize()
    results["peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1024**3, 2
    )
    results["load_s"] = round(load_s, 3)
    results["commit"] = commit

    print("RESULTS " + json.dumps(results, indent=2, default=str))

    fusion = results["stats_after_concurrent"].get("fusion", {})
    denoise = fusion.get("denoise", {})
    text_fusion = {
        key: value
        for key, value in fusion.items()
        if key.startswith("text.") and isinstance(value, dict)
    }
    assert denoise.get("fused_calls", 0) >= 1, denoise
    assert denoise.get("max_group_rows", 0) >= 4, denoise
    assert any(
        value.get("fused_calls", 0) >= 1 for value in text_fusion.values()
    ), text_fusion
    assert results["hk_single_vs_legacy_mean_abs"] < 0.05, results
    return results


@app.local_entrypoint()
def main():
    run_gpu_validation.remote()
