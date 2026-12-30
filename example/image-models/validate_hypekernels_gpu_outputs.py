"""GPU output comparison for HypeKernels vs legacy with SD3.5 Medium."""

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
aquiles_volume = modal.Volume.from_name("aquiles-cache", create_if_missing=True)

app = modal.App("hypekernels-gpu-outputs")

PROMPT = "A capybara holding a sign that reads Hello World"
STEPS = 40
HEIGHT = 512
WIDTH = 512
GUIDANCE = 4.0
SEEDS = (1234, 5678)
OUTPUT_SUBDIR = "/images/hypekernels_eval_40steps"
OUTPUT_DIR = f"/root/.local/share{OUTPUT_SUBDIR}"


@app.function(
    image=aquiles_image,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    gpu="L40S:1",
    timeout=900,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.local/share": aquiles_volume,
    },
)
def run_output_comparison():
    import subprocess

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

    import os
    import sys

    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    import asyncio
    import dataclasses
    import gc
    import json
    import time
    from pathlib import Path

    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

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

    def compare(left: Image.Image, right: Image.Image) -> dict:
        left_arr = np.asarray(left.convert("RGB"), dtype=np.float32)
        right_arr = np.asarray(right.convert("RGB"), dtype=np.float32)
        diff = np.abs(left_arr - right_arr)
        return {
            "mean_abs_0_255": float(diff.mean()),
            "max_abs_0_255": float(diff.max()),
            "p99_abs_0_255": float(np.percentile(diff, 99)),
            "fraction_pixels_diff_gt_2": float((diff.max(axis=2) > 2.0).mean()),
            "mean_abs_normalized": float(diff.mean() / 255.0),
        }

    def vram_snapshot() -> dict:
        torch.cuda.synchronize()
        return {
            "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
            "peak_allocated_gb": round(
                torch.cuda.max_memory_allocated() / 1024**3, 3
            ),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        }

    def reset_peak() -> None:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    async def exercise():
        results = {}
        images = {}
        vram = {"after_load": vram_snapshot()}

        legacy_bp = BatchPipeline(
            request_scoped_pipeline=pipeline,
            max_batch_size=1,
            batch_timeout=0.01,
            worker_sleep=0.001,
        )
        await legacy_bp.start()
        try:
            for seed in SEEDS:
                reset_peak()
                started_at = time.perf_counter()
                image = await legacy_bp.submit(
                    prompt=PROMPT,
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=STEPS,
                    device="cuda",
                    timeout=600.0,
                    num_images_per_prompt=1,
                    seed=seed,
                    guidance_scale=GUIDANCE,
                )
                elapsed = time.perf_counter() - started_at
                assert isinstance(image, Image.Image), type(image)
                images[f"legacy_seed{seed}"] = image
                results[f"legacy_seed{seed}_s"] = round(elapsed, 3)
                vram[f"legacy_single_seed{seed}"] = vram_snapshot()

            reset_peak()
            started_at = time.perf_counter()
            legacy_pair = await legacy_bp.submit(
                prompt=PROMPT,
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=STEPS,
                device="cuda",
                timeout=600.0,
                num_images_per_prompt=2,
                seed=SEEDS[0],
                guidance_scale=GUIDANCE,
            )
            results["legacy_n2_batch_s"] = round(time.perf_counter() - started_at, 3)
            assert isinstance(legacy_pair, list) and len(legacy_pair) == 2
            vram["legacy_n2_batch"] = vram_snapshot()
        finally:
            await legacy_bp.stop()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        reset_peak()
        engine = HypeKernelsEngine(
            pipeline, wrapper.hypekernels_adapter(), hconf, launch=launch
        )
        assert engine.available, f"engine unavailable: {engine.unavailable_reason}"
        bp = BatchPipeline(
            request_scoped_pipeline=pipeline,
            max_batch_size=2,
            batch_timeout=0.01,
            worker_sleep=0.001,
            hypekernels_engine=engine,
        )
        await bp.start()
        assert engine.started is True
        vram["engine_start"] = vram_snapshot()
        try:
            reset_peak()
            started_at = time.perf_counter()
            hk_single = await bp.submit(
                prompt=PROMPT,
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=STEPS,
                device="cuda",
                timeout=600.0,
                num_images_per_prompt=1,
                seed=SEEDS[0],
                guidance_scale=GUIDANCE,
            )
            results["hk_single_seed1234_s"] = round(
                time.perf_counter() - started_at, 3
            )
            assert isinstance(hk_single, Image.Image), type(hk_single)
            images["hypekernels_single_seed1234"] = hk_single
            results["stats_after_single"] = engine.stats()
            vram["hk_single_cold"] = vram_snapshot()

            reset_peak()
            started_at = time.perf_counter()
            fused_results = await asyncio.gather(
                bp.submit(
                    prompt=PROMPT,
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=STEPS,
                    device="cuda",
                    timeout=600.0,
                    num_images_per_prompt=1,
                    seed=SEEDS[0],
                    guidance_scale=GUIDANCE,
                ),
                bp.submit(
                    prompt=PROMPT,
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=STEPS,
                    device="cuda",
                    timeout=600.0,
                    num_images_per_prompt=1,
                    seed=SEEDS[1],
                    guidance_scale=GUIDANCE,
                ),
            )
            results["hk_fused_pair_s"] = round(time.perf_counter() - started_at, 3)
            for seed, image in zip(SEEDS, fused_results):
                assert isinstance(image, Image.Image), type(image)
                images[f"hypekernels_fused_seed{seed}"] = image
            results["stats_after_fused_pair"] = engine.stats()
            vram["hk_fused_pair"] = vram_snapshot()
            gc.collect()
            torch.cuda.synchronize()
            vram["hk_fused_pair_idle_after"] = vram_snapshot()
        finally:
            await bp.stop()
        return results, images, vram

    results, images, vram = asyncio.run(exercise())
    torch.cuda.synchronize()

    ray_of_results = {key: images[key] for key in sorted(images)}
    metrics = {
        "prompt": PROMPT,
        "num_inference_steps": STEPS,
        "height": HEIGHT,
        "width": WIDTH,
        "guidance_scale": GUIDANCE,
        "seeds": list(SEEDS),
        "model": MODEL_NAME,
        "commit": commit,
        "load_s": round(load_s, 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "vram": vram,
        "vram_overhead": {
            "fused_pair_peak_allocated_minus_legacy_n2_peak_allocated_gb": round(
                vram["hk_fused_pair"]["peak_allocated_gb"]
                - vram["legacy_n2_batch"]["peak_allocated_gb"],
                3,
            ),
            "fused_pair_peak_allocated_minus_legacy_single_peak_allocated_gb": round(
                vram["hk_fused_pair"]["peak_allocated_gb"]
                - vram["legacy_single_seed1234"]["peak_allocated_gb"],
                3,
            ),
            "engine_start_peak_allocated_gb": vram["engine_start"][
                "peak_allocated_gb"
            ],
            "fused_pair_idle_after_allocated_gb": vram["hk_fused_pair_idle_after"][
                "allocated_gb"
            ],
        },
        "hypekernels_config": dataclasses.asdict(hconf),
        "timings_and_stats": results,
        "comparisons": {
            "hk_single_1234_vs_legacy_1234": compare(
                images["hypekernels_single_seed1234"],
                images["legacy_seed1234"],
            ),
            "hk_fused_1234_vs_legacy_1234": compare(
                images["hypekernels_fused_seed1234"],
                images["legacy_seed1234"],
            ),
            "hk_fused_5678_vs_legacy_5678": compare(
                images["hypekernels_fused_seed5678"],
                images["legacy_seed5678"],
            ),
            "hk_fused_1234_vs_hk_single_1234": compare(
                images["hypekernels_fused_seed1234"],
                images["hypekernels_single_seed1234"],
            ),
            "legacy_1234_vs_legacy_5678": compare(
                images["legacy_seed1234"], images["legacy_seed5678"]
            ),
        },
    }

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, image in ray_of_results.items():
        image.convert("RGB").save(out_dir / f"{name}.png")

    def with_label(image: Image.Image, label: str) -> Image.Image:
        panel = Image.new("RGB", (image.width, image.height + 36), (255, 255, 255))
        panel.paste(image.convert("RGB"), (0, 36))
        draw = ImageDraw.Draw(panel)
        try:
            font = ImageFont.load_default(size=18)
        except TypeError:
            font = ImageFont.load_default()
        draw.text((8, 8), label, fill=(0, 0, 0), font=font)
        return panel

    diff_arr = np.abs(
        np.asarray(images["hypekernels_fused_seed1234"].convert("RGB"), dtype=np.float32)
        - np.asarray(images["legacy_seed1234"].convert("RGB"), dtype=np.float32)
    )
    diff_image = Image.fromarray(np.clip(diff_arr * 8.0, 0, 255).astype(np.uint8))
    panels = [
        with_label(images["legacy_seed1234"], "legacy seed=1234"),
        with_label(images["hypekernels_single_seed1234"], "HypeKernels single seed=1234"),
        with_label(images["hypekernels_fused_seed1234"], "HypeKernels fused seed=1234"),
        with_label(images["legacy_seed5678"], "legacy seed=5678"),
        with_label(images["hypekernels_fused_seed5678"], "HypeKernels fused seed=5678"),
        with_label(diff_image, "abs diff x8: fused vs legacy (seed=1234)"),
    ]
    cols = 3
    rows = 2
    panel_w, panel_h = panels[0].size
    sheet = Image.new("RGB", (panel_w * cols, panel_h * rows), (255, 255, 255))
    for index, panel in enumerate(panels):
        row, col = divmod(index, cols)
        sheet.paste(panel, (col * panel_w, row * panel_h))
    sheet.save(out_dir / "comparison.png")

    metrics["output_dir_in_volume"] = f"aquiles-cache:{OUTPUT_SUBDIR}"
    metrics["saved_files"] = sorted(
        [f"{name}.png" for name in ray_of_results] + ["comparison.png", "metrics.json"]
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    aquiles_volume.commit()

    print("OUTPUT_RESULTS " + json.dumps(metrics, indent=2, sort_keys=True))
    return metrics


@app.local_entrypoint()
def main():
    run_output_comparison.remote()
