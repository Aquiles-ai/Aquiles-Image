import typer
from pathlib import Path
from typing import List, Optional

app = typer.Typer()

bench_app = typer.Typer(help="Benchmark utilities for Aquiles-Image servers.")

from aquilesimage.cli.branding import (
    config_view,
    download_status,
    err,
    hint,
    info,
    model_not_found,
    ok,
    startup_banner,
    validation_error,
    warn,
)

@app.command("hello")
def greet(name: str = typer.Option(..., help="Name to greet")):
    ok(f"Hello, {name}!")


@app.command("serve")
def serve(
    host: str = typer.Option("0.0.0.0", help="Host where Aquiles-Image will be executed"),
    port: int = typer.Option(5500, help="Port where Aquiles-Image will be executed"),
    model: Optional[str] = typer.Option(None, help="The model to use for image generation."),
    served_model_name: Optional[List[str]] = typer.Option(None, "--served-model-name", help="Model name(s) exposed by the API. Repeat the flag or separate names with commas. Requests may use any alias or the canonical model id."),
    model_reference_pipeline: Optional[str] = typer.Option(None, "--model-reference-pipeline", help="Natively supported image model whose pipeline implementation loads --model (for merged fine-tunes or architecture-compatible checkpoints). Mutually exclusive with --auto-pipeline."),
    api_key: Optional[str] = typer.Option(None, help="API KEY enabled to make requests"),
    max_concurrent_infer: Optional[int] = typer.Option(None, help="Maximum concurrent inferences"),
    block_request: Optional[bool] = typer.Option(None, "--block-request/--no-block-request", help="Block requests during maximum concurrent inferences"),
    force: bool = typer.Option(False, "--force", is_flag=True, help="Force overwrite existing configuration"),
    load_model: Optional[bool] = typer.Option(None, "--load-model/--no-load-model", help="Load the model at startup. --no-load-model enables dev mode (synthetic responses) and persists the setting; use --load-model to leave dev mode."),
    set_steps: Optional[int] = typer.Option(None, help="Set the steps that the model will use"),
    auto_pipeline: Optional[bool] = typer.Option(None, "--auto-pipeline/--no-auto-pipeline", help="Load a model that is compatible with diffusers but is not mentioned in the Aquiles-Image documentation"),
    device_map: Optional[str] = typer.Option(None, help="Device map option in which to load the model (Only compatible with diffusers/FLUX.2-dev-bnb-4bit)"),
    dist_inference: Optional[bool] = typer.Option(None, "--dist-inference/--no-dist-inference", help="Use distributed inference"),
    max_batch_size: Optional[int] = typer.Option(None, help="Maximum number of requests to group in a single batch for inference"),
    batch_timeout: Optional[float] = typer.Option(None, help="Maximum time (in seconds) to wait before processing a batch even if not full"),
    worker_sleep: Optional[float] = typer.Option(None, help="Time (in seconds) the worker sleeps between checking for new batch requests"),
    auto_pipeline_type: Optional[str] = typer.Option(None, help="You must specify the AutoPipeline type with '--auto-pipeline-type t2i (Text to Image) or i2i (Image to Image)'"),
    username: Optional[str] = typer.Option(None, help="Username for the playground (enables playground if set along with --password)"),
    password: Optional[str] = typer.Option(None, help="Password for the playground (enables playground if set along with --username)"),
    guidance_scale: Optional[float] = typer.Option(None, help="Guidance scale value for image generation"),
    seed: Optional[int] = typer.Option(None, help="Seed for reproducible image generation"),
    load_lora: Optional[bool] = typer.Option(None, "--load-lora/--no-load-lora", help="Enable LoRA loading from a config file"),
    lora_config: Optional[str] = typer.Option(None, "--lora-config", help="Path to the LoRA config JSON file (relative or absolute)"),
    mode: Optional[str] = typer.Option(None,"--mode", help="Compilation mode: 'eager' applies diffusers' base optimizations only (default behavior); 'piecewise' additionally compiles the pipeline per-shape via warmup compilation."),
    cpu_offload: Optional[bool] = typer.Option(None, "--cpu-offload/--no-cpu-offload", help="Enable CPU offloading for SD3/SD3.5 pipelines (StableDiffusion3Pipeline) to reduce VRAM usage. Other pipelines ignore this option."),
    inductor_cache_dir: Optional[str] = typer.Option(None, "--inductor-cache-dir", help="Base directory for the torch inductor / AI compiler cache. A versioned subdirectory per toolchain+model is created inside."),
    image_dir: Optional[str] = typer.Option(None, "--image-dir", help="Directory where generated images are stored. Defaults to AQUILES_IMAGE_DIR or the system temp directory."),
    public_url: Optional[str] = typer.Option(None, "--public-url", help="Public base URL used to build image links (for example https://images.example.com). Defaults to the request Host header."),
    hyperkernels: Optional[bool] = typer.Option(None, "--hyperkernels/--no-hyperkernels", help="Enable HyperKernels continuous batching for supported pipelines (initial scope: SD3/SD3.5 text-to-image). Falls back to the legacy path when unsupported."),
    hyperkernels_max_num_seqs: Optional[int] = typer.Option(None, "--hyperkernels-max-num-seqs", help="Maximum concurrent requests admitted by HyperKernels"),
    hyperkernels_max_num_images: Optional[int] = typer.Option(None, "--hyperkernels-max-num-images", help="Maximum images in flight in HyperKernels"),
    hyperkernels_max_num_pixels: Optional[int] = typer.Option(None, "--hyperkernels-max-num-pixels", help="Maximum requested pixels in flight in HyperKernels"),
    hyperkernels_delay_ms: Optional[float] = typer.Option(None, "--hyperkernels-delay-ms", help="Initial admission wait (ms) for HyperKernels"),
    hyperkernels_fusion_window_ms: Optional[float] = typer.Option(None, "--hyperkernels-fusion-window-ms", help="Denoiser forward fusion window (ms) for HyperKernels"),
    hyperkernels_text_fusion_window_ms: Optional[float] = typer.Option(None, "--hyperkernels-text-fusion-window-ms", help="Text encoder forward fusion window (ms) for HyperKernels"),
    hyperkernels_coalesce_text_encoder: Optional[bool] = typer.Option(None, "--hyperkernels-coalesce-text-encoder/--no-hyperkernels-coalesce-text-encoder", help="Coalesce concurrent text encoder forwards in HyperKernels"),
    hyperkernels_embedding_cache_size: Optional[int] = typer.Option(None, "--hyperkernels-embedding-cache-size", help="Prompt embedding cache entries for HyperKernels (0 disables)"),
    hyperkernels_vae_decode_overlap: Optional[bool] = typer.Option(None, "--hyperkernels-vae-decode-overlap/--no-hyperkernels-vae-decode-overlap", help="Overlap CUDA VAE decode on a side stream in HyperKernels")
):
    """Start the Aquiles-Image server."""

    if auto_pipeline_type is not None and auto_pipeline_type not in ("t2i", "i2i"):
        err("--auto-pipeline-type must be 't2i' or 'i2i'")
        raise typer.Exit(code=1)

    if load_lora and lora_config is None:
        err("--load-lora requires --lora-config to be specified")
        raise typer.Exit(code=1)

    if public_url is not None and not public_url.startswith(("http://", "https://")):
        err("--public-url must start with http:// or https://")
        raise typer.Exit(code=1)

    if model_reference_pipeline is not None:
        model_reference_pipeline = model_reference_pipeline.strip()
        if not model_reference_pipeline:
            err("--model-reference-pipeline must not be empty")
            raise typer.Exit(code=1)

    if auto_pipeline is True and model_reference_pipeline is not None:
        err("--model-reference-pipeline cannot be combined with --auto-pipeline")
        raise typer.Exit(code=1)

    for flag_name, flag_value, minimum in (
        ("--hyperkernels-max-num-seqs", hyperkernels_max_num_seqs, 1),
        ("--hyperkernels-max-num-images", hyperkernels_max_num_images, 1),
        ("--hyperkernels-max-num-pixels", hyperkernels_max_num_pixels, 1),
        ("--hyperkernels-delay-ms", hyperkernels_delay_ms, 0),
        ("--hyperkernels-fusion-window-ms", hyperkernels_fusion_window_ms, 0),
        ("--hyperkernels-text-fusion-window-ms", hyperkernels_text_fusion_window_ms, 0),
        ("--hyperkernels-embedding-cache-size", hyperkernels_embedding_cache_size, 0),
    ):
        if flag_value is not None and flag_value < minimum:
            err(f"{flag_name} must be >= {minimum}")
            raise typer.Exit(code=1)

    try:
        from aquilesimage.configs import (
            load_config_cli,
            configs_image_serve,
            config_file_exists,
            create_basic_config_if_not_exists
        )
        from aquilesimage.models import ConfigsServe
        from aquilesimage.utils import _build_allowed_users
        from aquilesimage.utils.model_identity import (
            parse_served_model_names,
            validate_model_identity_config,
        )
    except ImportError as e:
        err(f"Error importing configuration modules: {e}")
        raise typer.Exit(code=1)

    config_exists = config_file_exists()

    if not config_exists:
        if model:
            info(f"No configuration found. Creating basic configuration with model: {model}")
            try:
                if load_model is False:
                    create_basic_config_if_not_exists(model, False)
                else:
                    create_basic_config_if_not_exists(model)
            except Exception as e:
                err(f"Error creating basic configuration: {e}")
                raise typer.Exit(code=1)
        else:
            try:
                create_basic_config_if_not_exists()
            except Exception as e:
                err(f"Error creating default configuration: {e}")
                raise typer.Exit(code=1)

    try:
        conf = load_config_cli()
    except Exception as e:
        err(f"Error loading configuration: {e}")
        raise typer.Exit(code=1)

    model_from_config = conf.get("model")
    final_model = model or model_from_config

    if not final_model:
        err("No model specified. Use --model parameter or configure one first.")
        hint("aquiles-image serve --model <model-id>")
        raise typer.Exit(code=1)

    stored_reference = conf.get("model_reference_pipeline")
    stored_auto_pipeline = conf.get("auto_pipeline")

    if model_reference_pipeline is not None:
        final_reference = model_reference_pipeline
        final_auto_pipeline = auto_pipeline if auto_pipeline is not None else False
    else:
        final_reference = stored_reference
        final_auto_pipeline = auto_pipeline if auto_pipeline is not None else stored_auto_pipeline
        if auto_pipeline is True:
            final_reference = None

    if served_model_name is not None:
        try:
            final_served_model_name = parse_served_model_names(served_model_name)
        except ValueError as e:
            err(str(e))
            raise typer.Exit(code=1)
        if not final_served_model_name:
            err("--served-model-name requires at least one non-empty model name")
            raise typer.Exit(code=1)
    else:
        try:
            final_served_model_name = parse_served_model_names(conf.get("served_model_name"))
        except ValueError as e:
            err(str(e))
            raise typer.Exit(code=1)

    try:
        final_served_model_name, final_reference = validate_model_identity_config(
            model=final_model,
            served_model_name=final_served_model_name,
            model_reference_pipeline=final_reference,
            auto_pipeline=final_auto_pipeline,
        )
    except ValueError as e:
        err(str(e))
        raise typer.Exit(code=1)

    config_needs_update = any([
        model is not None,
        served_model_name is not None,
        model_reference_pipeline is not None,
        api_key is not None,
        max_concurrent_infer is not None,
        block_request is not None,
        load_model is not None,
        set_steps is not None,
        auto_pipeline is not None,
        device_map is not None,
        dist_inference is not None,
        max_batch_size is not None,
        batch_timeout is not None,
        worker_sleep is not None,
        auto_pipeline_type is not None,
        username is not None,
        password is not None,
        guidance_scale is not None,
        seed is not None,
        load_lora is not None,
        lora_config is not None,
        mode is not None,
        cpu_offload is not None,
        inductor_cache_dir is not None,
        image_dir is not None,
        public_url is not None,
        hyperkernels is not None,
        hyperkernels_max_num_seqs is not None,
        hyperkernels_max_num_images is not None,
        hyperkernels_max_num_pixels is not None,
        hyperkernels_delay_ms is not None,
        hyperkernels_fusion_window_ms is not None,
        hyperkernels_text_fusion_window_ms is not None,
        hyperkernels_coalesce_text_encoder is not None,
        hyperkernels_embedding_cache_size is not None,
        hyperkernels_vae_decode_overlap is not None
    ])

    if config_needs_update:
        try:
            existing_api_keys = conf.get("allows_api_keys", [""])

            if api_key:
                existing_api_keys = [api_key] if api_key not in existing_api_keys else existing_api_keys

            updated_conf = ConfigsServe(
                model=final_model,
                model_reference_pipeline=final_reference,
                served_model_name=final_served_model_name or None,
                allows_api_keys=existing_api_keys,
                max_concurrent_infer=max_concurrent_infer if max_concurrent_infer is not None else conf.get("max_concurrent_infer"),
                block_request=block_request if block_request is not None else conf.get("block_request"),
                load_model=load_model if load_model is not None else conf.get("load_model", True),
                steps_n=set_steps if set_steps is not None else conf.get("steps_n"),
                auto_pipeline=final_auto_pipeline,
                device_map=device_map if device_map is not None else conf.get("device_map"),
                dist_inference=dist_inference if dist_inference is not None else conf.get("dist_inference"),
                max_batch_size=max_batch_size if max_batch_size is not None else conf.get("max_batch_size"),
                batch_timeout=batch_timeout if batch_timeout is not None else conf.get("batch_timeout"),
                worker_sleep=worker_sleep if worker_sleep is not None else conf.get("worker_sleep"),
                auto_pipeline_mode=auto_pipeline_type if auto_pipeline_type is not None else conf.get("auto_pipeline_mode"),
                guidance_scale=guidance_scale if guidance_scale is not None else conf.get("guidance_scale"),
                seed=seed if seed is not None else conf.get("seed"),
                allows_users=_build_allowed_users(username, password, conf),
                load_lora=load_lora if load_lora is not None else conf.get("load_lora"),
                lora_config_path=lora_config if lora_config is not None else conf.get("lora_config_path"),
                mode=mode if mode is not None else conf.get("mode", "eager"),
                cpu_offload=cpu_offload if cpu_offload is not None else conf.get("cpu_offload"),
                inductor_cache_dir=inductor_cache_dir if inductor_cache_dir is not None else conf.get("inductor_cache_dir"),
                image_dir=image_dir if image_dir is not None else conf.get("image_dir"),
                public_url=public_url if public_url is not None else conf.get("public_url"),
                hyperkernels=hyperkernels if hyperkernels is not None else conf.get("hyperkernels", False),
                hyperkernels_max_num_seqs=hyperkernels_max_num_seqs if hyperkernels_max_num_seqs is not None else conf.get("hyperkernels_max_num_seqs", 4),
                hyperkernels_max_num_images=hyperkernels_max_num_images if hyperkernels_max_num_images is not None else conf.get("hyperkernels_max_num_images", 16),
                hyperkernels_max_num_pixels=hyperkernels_max_num_pixels if hyperkernels_max_num_pixels is not None else conf.get("hyperkernels_max_num_pixels", 8 * 1024 * 1024),
                hyperkernels_delay_ms=hyperkernels_delay_ms if hyperkernels_delay_ms is not None else conf.get("hyperkernels_delay_ms", 10.0),
                hyperkernels_fusion_window_ms=hyperkernels_fusion_window_ms if hyperkernels_fusion_window_ms is not None else conf.get("hyperkernels_fusion_window_ms", 5.0),
                hyperkernels_text_fusion_window_ms=hyperkernels_text_fusion_window_ms if hyperkernels_text_fusion_window_ms is not None else conf.get("hyperkernels_text_fusion_window_ms", 2.0),
                hyperkernels_coalesce_text_encoder=hyperkernels_coalesce_text_encoder if hyperkernels_coalesce_text_encoder is not None else conf.get("hyperkernels_coalesce_text_encoder", True),
                hyperkernels_embedding_cache_size=hyperkernels_embedding_cache_size if hyperkernels_embedding_cache_size is not None else conf.get("hyperkernels_embedding_cache_size", 16),
                hyperkernels_vae_decode_overlap=hyperkernels_vae_decode_overlap if hyperkernels_vae_decode_overlap is not None else conf.get("hyperkernels_vae_decode_overlap", True)
            )

            configs_image_serve(updated_conf, force=True)
            ok("Configuration updated successfully.")

        except Exception as e:
            err(f"Error updating configuration: {e}")
            raise typer.Exit(code=1)

    try:
        import uvicorn
    except ImportError as e:
        err(f"Error importing uvicorn: {e}")
        raise typer.Exit(code=1)

    try:
        from aquilesimage.main import app as fastapi_app
    except Exception as e:
        err(f"Error loading application ({type(e).__name__}): {e}")
        raise typer.Exit(code=1)

    effective_load_model = load_model if load_model is not None else conf.get("load_model", True)
    startup_banner(
        host, port, final_model, len(conf),
        dev_mode=effective_load_model is False,
        served_model_name=final_served_model_name or None,
        model_reference_pipeline=final_reference,
    )

    try:
        from aquilesimage.utils.rich_logging import uvicorn_log_config
        uvicorn.run(fastapi_app, host=host, port=port, log_config=uvicorn_log_config())
    except KeyboardInterrupt:
        info("Server stopped by user.")
    except Exception as e:
        err(f"Error starting server: {e}")
        raise typer.Exit(code=1)


@app.command("configs")
def configs(
    show: bool = typer.Option(False, "--show", is_flag=True, help="Show current configuration"),
    reset: bool = typer.Option(False, "--reset", is_flag=True, help="Reset configuration to defaults"),
):
    """Manage Aquiles-Image configuration."""
    try:
        from aquilesimage.configs import load_config_cli, clear_config_cache
        import json
    except ImportError as e:
        err(f"Error importing required modules: {e}")
        raise typer.Exit(code=1)

    if reset:
        if typer.confirm("Are you sure you want to reset the configuration?"):
            try:
                clear_config_cache()
                ok("Configuration reset successfully.")
            except Exception as e:
                err(f"Error resetting configuration: {e}")
        return

    if show:
        try:
            conf = load_config_cli()
            if conf:
                info("Current configuration:")
                config_view(conf)
            else:
                warn("No configuration found.")
        except Exception as e:
            err(f"Error loading configuration: {e}")
        return

    ctx = typer.get_current_context()
    typer.echo(ctx.get_help())


@app.command("clean-images")
def clean_images(
    image_dir: Optional[str] = typer.Option(None, "--image-dir", help="Directory containing generated images. Defaults to the configured image_dir, AQUILES_IMAGE_DIR or the system temp directory."),
    older_than_minutes: float = typer.Option(60.0, "--older-than-minutes", help="Delete images older than this many minutes."),
    delete_all: bool = typer.Option(False, "--all", help="Delete every generated image, regardless of age."),
    dry_run: bool = typer.Option(False, "--dry-run", help="List the images that would be deleted without removing them."),
):
    """Delete generated image files from the configured image directory."""
    try:
        from aquilesimage.configs import load_config_cli
        from aquilesimage.utils.cleanup import delete_images, find_images, resolve_image_dir, total_size
    except ImportError as e:
        err(f"Error importing required modules: {e}")
        raise typer.Exit(code=1)

    if image_dir is None:
        try:
            image_dir = load_config_cli().get("image_dir")
        except Exception:
            image_dir = None

    directory = resolve_image_dir(image_dir)
    if not directory.is_dir():
        warn(f"Image directory does not exist: {directory}")
        return

    older_than_seconds = None if delete_all else max(0.0, older_than_minutes * 60.0)
    candidates = find_images(directory, older_than_seconds)
    if not candidates:
        ok(f"No images to delete in {directory}")
        return

    selected_bytes = total_size(candidates)
    info(f"Directory: {directory}")
    info(f"Images selected: {len(candidates)} ({selected_bytes / (1024 * 1024):.2f} MB)")

    if dry_run:
        for path in candidates:
            typer.echo(f"  {path}")
        warn("Dry run: no files were deleted.")
        return

    deleted, failed, bytes_freed = delete_images(candidates)
    ok(f"Deleted {len(deleted)} image(s), freed {bytes_freed / (1024 * 1024):.2f} MB.")

    if failed:
        warn(f"Failed to delete {len(failed)} image(s):")
        for path, reason in failed:
            typer.echo(f"  {path}: {reason}")
        raise typer.Exit(code=1)


@app.command("validate")
def validate():
    """Validate current configuration."""
    try:
        from aquilesimage.configs import load_config_cli
        from aquilesimage.models import ConfigsServe
        from aquilesimage.utils.model_identity import validate_model_identity_config
    except ImportError as e:
        err(f"Error importing required modules: {e}")
        raise typer.Exit(code=1)

    try:
        conf = load_config_cli()

        if not conf:
            err("No configuration found.")
            raise typer.Exit(code=1)

        parsed_conf = ConfigsServe(**conf)
        validate_model_identity_config(
            model=parsed_conf.model,
            served_model_name=parsed_conf.served_model_name,
            model_reference_pipeline=parsed_conf.model_reference_pipeline,
            auto_pipeline=parsed_conf.auto_pipeline,
        )
        ok("Configuration is valid.")

    except typer.Exit:
        raise
    except Exception as e:
        validation_error(str(e))
        hint("aquiles-image configs --reset")
        raise typer.Exit(code=1)

@app.command("gguf-download")
def gguf_download(
    model_id: str = typer.Option(..., help="Model ID from the Aquiles GGUF registry (e.g. 'flux1-dev-q4k')"),
):
    """Download a GGUF model from the Aquiles registry."""
    try:
        from aquilesimage.utils.gguf_utils import verify_registry, AQUILES_GGUF_REGISTRY
        from huggingface_hub import hf_hub_download
        import json
    except ImportError as e:
        err(f"Error importing required modules: {e}")
        raise typer.Exit(code=1)
 
    try:
        verify_registry()
    except Exception as e:
        err(f"Error verifying registry: {e}")
        raise typer.Exit(code=1)
 
    try:
        with open(AQUILES_GGUF_REGISTRY, "r", encoding="utf-8") as f:
            registry = json.load(f)
    except Exception as e:
        err(f"Error reading registry: {e}")
        raise typer.Exit(code=1)
 
    if model_id not in registry:
        model_not_found(model_id, registry.keys())
        raise typer.Exit(code=1)

    entry = registry[model_id]

    info(f"Downloading '{model_id}' from {entry['gguf_repo']}/{entry['gguf_file']}")
    try:
        with download_status("downloading model weights"):
            path = hf_hub_download(
                repo_id=entry["gguf_repo"],
                filename=entry["gguf_file"],
            )
        ok(f"Downloaded to: {path}")
    except Exception as e:
        err(f"Error downloading GGUF file: {e}")
        raise typer.Exit(code=1)
 
 
@app.command("gguf-update")
def gguf_update():
    """Update the local Aquiles GGUF registry from HuggingFace."""
    try:
        from aquilesimage.utils.gguf_utils import update_registry
    except ImportError as e:
        err(f"Error importing required modules: {e}")
        raise typer.Exit(code=1)
 
    info("Updating GGUF registry...")
    try:
        update_registry()
        ok("Registry updated successfully.")
    except Exception as e:
        err(f"Error updating registry: {e}")
        raise typer.Exit(code=1)

@bench_app.command("serve")
def bench_serve(
    config_bench: Path = typer.Option(
        ..., "--config-bench",
        help="Path to the bench config JSON generated with BenchConfig.save_config()"
    ),
    base_url: Optional[str] = typer.Option(None, help="Override target server"),
    api_key: Optional[str] = typer.Option(None, help="Override API key"),
    label: Optional[str] = typer.Option(None, help="Override run label"),
    num_prompts: Optional[int] = typer.Option(None, help="Override number of prompts"),
    result_dir: Optional[str] = typer.Option(None, help="Override directory for result files"),
):
    """Run an online serving benchmark against a running Aquiles-Image server."""
    try:
        from aquilesimage.bench.models import BenchConfig
        from aquilesimage.bench.runner import run_bench
    except ImportError as e:
        err(f"Error importing bench modules: {e}")
        hint("pip install 'aquiles-image[bench]'")
        raise typer.Exit(code=1)

    if not config_bench.is_file():
        err(f"Bench config not found: {config_bench}")
        raise typer.Exit(code=1)

    try:
        cfg = BenchConfig.model_validate_json(config_bench.read_text(encoding="utf-8"))
    except Exception as e:
        err(f"Invalid bench config: {e}")
        raise typer.Exit(code=1)

    overrides = {
        k: v for k, v in {
            "base_url": base_url,
            "api_key": api_key,
            "label": label,
            "num_prompts": num_prompts,
            "result_dir": result_dir,
        }.items() if v is not None
    }
    if overrides:
        cfg = cfg.model_copy(update=overrides)

    for warning in cfg.collect_warnings():
        warn(warning)

    info(f"target={cfg.base_url} num_prompts={cfg.num_prompts} label={cfg.label}")

    try:
        run_bench(cfg)
    except Exception as e:
        err(f"Benchmark failed: {e}")
        raise typer.Exit(code=1)


app.add_typer(bench_app, name="bench")


def cli():
    app()


if __name__ == "__main__":
    cli()