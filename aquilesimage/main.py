"""
Image generation, editing, and variance endpoints compatible with the OpenAI client.

APIs:
POST /images/edits    (edit)
POST /images/generations (generate)
"""

from __future__ import annotations
import asyncio
import base64
import gc
import io
import logging
import os
import pathlib
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Optional

import torch
import torch.multiprocessing as mp
from fastapi import (Depends, FastAPI, HTTPException, Request)
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image as PILImage
from pydantic import ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from aquilesimage.auth import (ACCESS_TOKEN_EXPIRE_MINUTES, authenticate_user,
                                create_access_token, get_current_user)
from aquilesimage.configs import load_config_app, load_config_cli
from aquilesimage.models import (CreateImageRequest, CreateVideoBody,
                                  DeletedVideoResource, EditImageBodyJsonParam,
                                  Image, ImageModel, ImageRefParam,
                                  ImagesResponse, ListModelsResponse, Model,
                                  ServerConfigs, VideoListResource, VideoModels, VideoQuality,
                                  VideoResource)
from aquilesimage.runtime.batch_inf import BatchPipeline
from aquilesimage.utils import (Utils, VideoTaskGeneration, build_image_url,
                                 create_dev_mode_response,
                                 create_dev_mode_video_response, getTypeModel,
                                 setup_colored_logger, verify_api_key, get_b_to_compile, total_to_compile)
from aquilesimage.utils.errors import (api_error, format_validation_errors,
                                        openai_error_response, status_message)
from aquilesimage.utils.image_inputs import read_image_ref, validate_image_ref
from aquilesimage.utils.model_identity import (normalize_model_name,
                                                public_model_names,
                                                resolve_requested_model,
                                                validate_model_identity_config)


DEV_MODE_IMAGE_URL = os.getenv("DEV_IMAGE_URL", "https://picsum.photos/1024/1024")
DEV_MODE_IMAGE_PATH = os.getenv("DEV_IMAGE_PATH", None)

SIZE_MAP: dict[str, tuple[int, int]] = {
    "1024x1024": (1024, 1024),
    "1536x1024": (1536, 1024),
    "1024x1536": (1024, 1536),
    "256x256":   (256,  256),
    "512x512":   (512,  512),
    "1792x1024": (1792, 1024),
    "1024x1792": (1024, 1792),
    "2048x2048": (2048, 2048)
}

IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

FLUX_MODELS = frozenset([
    ImageModel.FLUX_1_DEV, ImageModel.FLUX_1_KREA_DEV, ImageModel.FLUX_1_SCHNELL,
    ImageModel.FLUX_2_4BNB, ImageModel.FLUX_2, ImageModel.FLUX_2_KLEIN_4B,
    ImageModel.FLUX_2_KLEIN_9B, ImageModel.FLUX_2_KLEIN_9B_KV,
])

EDIT_SUPPORTED_MODELS = frozenset([
    ImageModel.FLUX_1_KONTEXT_DEV, ImageModel.FLUX_2_4BNB, ImageModel.FLUX_2,
    ImageModel.QWEN_IMAGE_EDIT_BASE, ImageModel.QWEN_IMAGE_EDIT_2511,
    ImageModel.QWEN_IMAGE_EDIT_2509, ImageModel.QWEN_IMAGE_2_1, ImageModel.FLUX_2_KLEIN_4B,
    ImageModel.FLUX_2_KLEIN_9B, ImageModel.GLM, ImageModel.FLUX_2_KLEIN_9B_KV,
    ImageModel.IDEOGRAM4_6,
])

VIDEO_MODELS = frozenset(VideoModels)

logger = setup_colored_logger("Aquiles-Image", logging.INFO)


@dataclass
class AppConfig:
    model_name: str = ""
    model_reference_pipeline: Optional[str] = None
    served_model_name: list[str] = field(default_factory=list)
    load_model: Optional[bool] = None
    auto_pipeline: Optional[bool] = None
    auto_type: Optional[str] = None
    device_map_flux2: Optional[str] = None
    dist_inference: Optional[bool] = None
    max_concurrent_infer: int = 4
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: Optional[int] = None
    load_lora: bool = False
    lora_config_path: Optional[str] = None
    allow_users: bool = False
    max_batch_size: int = 4
    batch_timeout: float = 0.5
    worker_sleep: float = 0.05
    mode: Literal["eager", "piecewise"] = "eager"
    cpu_offload: bool = False
    block_request: bool = False
    public_url: Optional[str] = None
    image_dir: Optional[str] = None
    inductor_cache_base: Optional[str] = None
    inductor_cache_dir: Optional[str] = None
    ai_compiler_cache_key: Optional[str] = None
    hyperkernels: bool = False
    hyperkernels_max_num_seqs: int = 4
    hyperkernels_max_num_images: int = 16
    hyperkernels_max_num_pixels: int = 8 * 1024 * 1024
    hyperkernels_delay_ms: float = 10.0
    hyperkernels_fusion_window_ms: float = 5.0
    hyperkernels_text_fusion_window_ms: float = 2.0
    hyperkernels_coalesce_text_encoder: bool = True
    hyperkernels_embedding_cache_size: int = 16
    hyperkernels_vae_decode_overlap: bool = True

    @property
    def effective_model(self) -> str:
        return self.model_reference_pipeline or self.model_name


cfg = AppConfig()
model_pipeline = None
request_pipe = None
initializer = None
batch_pipeline: Optional[BatchPipeline] = None
worker_manager: Optional[Any] = None
pipeline_lock = threading.Lock()
video_task_gen: Optional[VideoTaskGeneration] = None

def parse_size(size: Optional[str]) -> tuple[int, int, str]:
    h, w = SIZE_MAP.get(size or "", (1024, 1024))
    canonical = size if size in SIZE_MAP else "1024x1024"
    return h, w, canonical


def default_num_inference_steps() -> int:
    return 12 if cfg.effective_model == ImageModel.IDEOGRAM4_6 else 30


def _request_base_url(request: Request) -> str:
    if cfg.public_url:
        return cfg.public_url.rstrip("/")
    return str(request.base_url).rstrip("/")


def _resolve_requested_model(requested_model: Optional[str], param: str = "model") -> str:
    resolved = resolve_requested_model(requested_model, cfg.model_name, cfg.served_model_name)
    if resolved is None:
        requested_id = normalize_model_name(requested_model) or requested_model
        raise api_error(
            404,
            f"The model `{requested_id}` does not exist",
            param=param,
            code="model_not_found",
        )
    return resolved

class DummyOutput:
    def __init__(self, images):
        self.images = images if isinstance(images, list) else [images]

def build_images_response(
    output: DummyOutput,
    utils_app: Utils,
    response_format: str,
    output_format: str,
    size: Optional[str],
    quality: Optional[str],
    background: Optional[str],
    base_url: str,
    skip_size: bool = False,
    output_compression: Optional[int] = None,
) -> ImagesResponse:
    output_format = (output_format or "png").lower()
    if output_format == "jpg":
        output_format = "jpeg"

    images_data = []
    for img in output.images:
        if response_format == "b64_json":
            encoded = utils_app.encode_image(img, output_format, output_compression)
            images_data.append(Image(b64_json=base64.b64encode(encoded).decode()))
        else:
            filename = utils_app.save_image(img, output_format, output_compression)
            images_data.append(Image(url=build_image_url(base_url, filename)))

    payload: dict[str, Any] = {"created": int(time.time()), "data": images_data}
    if not skip_size and size:
        payload["size"] = size
    if quality:
        payload["quality"] = quality
    if background:
        payload["background"] = background
    if output_format:
        payload["output_format"] = output_format
    return ImagesResponse(**payload)


def _load_lora_conf(cfg: AppConfig):
    if cfg.load_lora and cfg.lora_config_path:
        from aquilesimage.configs import load_lora_config
        conf = load_lora_config(cfg.lora_config_path)
        if conf is None:
            logger.warning("LoRA config could not be loaded. Continuing without LoRA.")
            cfg.load_lora = False
            return None
        return conf
    return None


def _init_batch_pipeline(request_scoped_pipe, device_ids, cfg: AppConfig, work_queues=None, result_queues=None, is_dist=False, hyperkernels_engine=None) -> BatchPipeline:
    return BatchPipeline(
        request_scoped_pipeline=request_scoped_pipe,
        work_queues=work_queues,
        result_queues=result_queues,
        max_batch_size=cfg.max_batch_size,
        batch_timeout=cfg.batch_timeout,
        worker_sleep=cfg.worker_sleep,
        is_dist=is_dist,
        device_ids=device_ids or None,
        hyperkernels_engine=hyperkernels_engine,
    )


def _build_hyperkernels_engine(pipeline_wrapper, cfg: AppConfig):
    if not cfg.hyperkernels:
        return None
    try:
        getter = getattr(pipeline_wrapper, "hyperkernels_adapter", None)
        adapter = getter() if callable(getter) else None
    except Exception as exc:
        logger.warning(
            "HyperKernels adapter detection failed for '%s' (%s); using legacy batch path",
            cfg.effective_model,
            exc,
        )
        return None
    if adapter is None:
        logger.warning(
            "HyperKernels requested but pipeline '%s' does not opt in; using legacy batch path",
            cfg.effective_model,
        )
        return None
    if cfg.dist_inference:
        logger.warning("HyperKernels is single-device only; using distributed path")
        return None
    from aquilesimage.hyperkernels import (
        HyperKernelsConfig,
        HyperKernelsEngine,
        LaunchCapabilities,
    )

    try:
        hconf = HyperKernelsConfig(
            enabled=True,
            max_num_seqs=cfg.hyperkernels_max_num_seqs,
            max_num_images=cfg.hyperkernels_max_num_images,
            max_num_pixels=cfg.hyperkernels_max_num_pixels,
            delay_ms=cfg.hyperkernels_delay_ms,
            fusion_window_ms=cfg.hyperkernels_fusion_window_ms,
            text_fusion_window_ms=cfg.hyperkernels_text_fusion_window_ms,
            coalesce_text_encoder=cfg.hyperkernels_coalesce_text_encoder,
            embedding_cache_size=cfg.hyperkernels_embedding_cache_size,
            vae_decode_overlap=cfg.hyperkernels_vae_decode_overlap,
        )
    except ValueError as exc:
        logger.warning("Invalid HyperKernels configuration (%s); using legacy batch path", exc)
        return None

    launch = LaunchCapabilities(
        cpu_offload=bool(cfg.cpu_offload or getattr(pipeline_wrapper, "cpu_offload_enabled", False)),
        load_lora=bool(cfg.load_lora),
        dist_inf=bool(cfg.dist_inference),
        mode=cfg.mode,
    )
    try:
        engine = HyperKernelsEngine(
            pipeline_wrapper.pipeline,
            adapter,
            hconf,
            launch=launch,
        )
    except Exception as exc:
        logger.warning(
            "HyperKernels initialization failed for '%s' (%s); using legacy batch path",
            cfg.effective_model,
            exc,
        )
        return None
    if not engine.available:
        logger.warning(
            "HyperKernels disabled for '%s': %s. Using legacy batch path.",
            cfg.effective_model,
            engine.unavailable_reason,
        )
        return None
    logger.info(hconf.describe())
    return engine


def _config_bool(raw: Dict[str, Any], key: str, default: bool) -> bool:
    value = raw.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
    logger.warning("Invalid boolean config %s=%r; using %r", key, value, default)
    return default


def _config_number(raw: Dict[str, Any], key: str, default: Any, cast):
    value = raw.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        logger.warning("Invalid numeric config %s=%r; using %r", key, value, default)
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        logger.warning("Invalid numeric config %s=%r; using %r", key, value, default)
        return default


def _load_video_pipeline(cfg: AppConfig):
    from aquilesimage.pipelines.video import ModelVideoPipelineInit
    init = ModelVideoPipelineInit(cfg.model_name)
    pipeline = init.initialize_pipeline()
    pipeline.start()
    return pipeline, None, None


def _load_distributed_pipeline(cfg: AppConfig):
    from aquilesimage.runtime.worker_manager import WorkerManager

    logger.info("Initializing distributed inference...")

    if cfg.mode == "piecewise":
        from aquilesimage.configs import ensure_inductor_cache

        cache_info = ensure_inductor_cache(cfg.model_name, cfg.mode, base_dir=cfg.inductor_cache_base)
        cfg.inductor_cache_dir = cache_info["path"]
        cfg.ai_compiler_cache_key = cache_info["key"]

    mp.set_start_method("spawn", force=True)

    wm = WorkerManager(model_name=cfg.model_name, config=vars(cfg), num_workers=None)
    wm.start()
    work_q, result_q = wm.get_queues()
    device_ids = wm.get_device_ids()

    class _DummyInit:
        device = None

    bp = _init_batch_pipeline(None, device_ids, cfg, work_q, result_q, is_dist=True)
    logger.info(f"Distributed inference ready — workers: {device_ids}")
    return None, None, _DummyInit(), bp, wm, device_ids


def _load_single_pipeline(cfg: AppConfig, conf_lora):
    from aquilesimage.pipelines import ModelPipelineInit
    from aquilesimage.runtime.ai_compiler import AICompiler

    cache_info = None
    if cfg.mode == "piecewise":
        from aquilesimage.configs import ensure_inductor_cache

        cache_info = ensure_inductor_cache(cfg.model_name, cfg.mode, base_dir=cfg.inductor_cache_base)
        cfg.inductor_cache_dir = cache_info["path"]
        cfg.ai_compiler_cache_key = cache_info["key"]

    kwargs = dict(
        load_lora=cfg.load_lora,
        conf_lora=conf_lora,
        mode=cfg.mode,
        cpu_offload=cfg.cpu_offload,
        reference_pipeline=cfg.model_reference_pipeline,
    )
    if cfg.auto_pipeline:
        init = ModelPipelineInit(model=cfg.model_name, auto_pipeline=True, auto_type=cfg.auto_type, **kwargs)
    elif cfg.device_map_flux2 == "cuda" and cfg.effective_model == ImageModel.FLUX_2_4BNB:
        init = ModelPipelineInit(model=cfg.model_name, device_map_flux2="cuda", **kwargs)
    else:
        init = ModelPipelineInit(model=cfg.model_name, **kwargs)

    pipeline = init.initialize_pipeline()
    pipeline.start()

    if getattr(pipeline, "pipeline", None) is None:
        raise RuntimeError(
            f"Model '{cfg.model_name}' did not produce a loaded pipeline. "
            "Check that the model is supported and that a CUDA/MPS device is available."
        )

    hyperkernels_engine = _build_hyperkernels_engine(pipeline, cfg)
    bp = _init_batch_pipeline(pipeline.pipeline, [], cfg, hyperkernels_engine=hyperkernels_engine)
    logger.info(f"Model '{cfg.model_name}' loaded successfully")
    if cfg.mode == "piecewise":
        ttc = total_to_compile(cfg.max_batch_size)
        b_to_compile = get_b_to_compile(cfg.max_batch_size)
        hpk = AICompiler(pipeline, b_to_compile, cache_info=cache_info)
        logger.info(f"Total number of builds to be performed: {ttc}")
        hpk.compiles()
    return pipeline, pipeline.pipeline, init, bp


def load_models():
    global model_pipeline, request_pipe, initializer, batch_pipeline, worker_manager, cfg

    raw = load_config_cli(use_cache=False)

    cfg.model_name       = normalize_model_name(raw.get("model")) or ""
    cfg.model_reference_pipeline = raw.get("model_reference_pipeline") or None
    raw_served_model_name = raw.get("served_model_name")
    cfg.load_model       = raw.get("load_model")
    if cfg.load_model is None:
        cfg.load_model = True
    cfg.auto_pipeline    = raw.get("auto_pipeline")
    cfg.device_map_flux2 = raw.get("device_map")
    cfg.dist_inference   = raw.get("dist_inference")
    cfg.auto_type        = raw.get("auto_pipeline_mode")
    cfg.guidance_scale   = raw.get("guidance_scale")
    cfg.seed             = raw.get("seed")
    cfg.load_lora        = raw.get("load_lora") or False
    cfg.lora_config_path = raw.get("lora_config_path")
    cfg.steps            = int(raw["steps_n"]) if raw.get("steps_n") else None
    cfg.max_concurrent_infer = int(raw["max_concurrent_infer"]) if raw.get("max_concurrent_infer") else 4
    cfg.max_batch_size   = int(raw["max_batch_size"]) if raw.get("max_batch_size") else 4
    cfg.batch_timeout    = float(raw["batch_timeout"]) if raw.get("batch_timeout") else 0.5
    cfg.worker_sleep     = float(raw["worker_sleep"]) if raw.get("worker_sleep") else 0.05
    cfg.mode = raw.get("mode") or "eager"
    cfg.cpu_offload = bool(raw.get("cpu_offload") or False)
    cfg.block_request = bool(raw.get("block_request") or False)
    cfg.public_url = raw.get("public_url") or None
    cfg.image_dir = raw.get("image_dir") or None
    cfg.inductor_cache_base = raw.get("inductor_cache_dir") or None
    cfg.hyperkernels = _config_bool(raw, "hyperkernels", False)
    cfg.hyperkernels_max_num_seqs = _config_number(raw, "hyperkernels_max_num_seqs", 4, int)
    cfg.hyperkernels_max_num_images = _config_number(raw, "hyperkernels_max_num_images", 16, int)
    cfg.hyperkernels_max_num_pixels = _config_number(raw, "hyperkernels_max_num_pixels", 8 * 1024 * 1024, int)
    cfg.hyperkernels_delay_ms = _config_number(raw, "hyperkernels_delay_ms", 10.0, float)
    cfg.hyperkernels_fusion_window_ms = _config_number(raw, "hyperkernels_fusion_window_ms", 5.0, float)
    cfg.hyperkernels_text_fusion_window_ms = _config_number(raw, "hyperkernels_text_fusion_window_ms", 2.0, float)
    cfg.hyperkernels_coalesce_text_encoder = _config_bool(raw, "hyperkernels_coalesce_text_encoder", True)
    cfg.hyperkernels_embedding_cache_size = _config_number(raw, "hyperkernels_embedding_cache_size", 16, int)
    cfg.hyperkernels_vae_decode_overlap = _config_bool(raw, "hyperkernels_vae_decode_overlap", True)

    allows = raw.get("allows_users") or []
    cfg.allow_users = bool(allows)
    logger.info(f"{'There are' if cfg.allow_users else 'No'} users{f': {len(allows)}' if cfg.allow_users else ''}")

    if not cfg.model_name:
        raise ValueError("No model specified in configuration. Please configure a model first.")

    try:
        served_names, reference_pipeline = validate_model_identity_config(
            model=cfg.model_name,
            served_model_name=raw_served_model_name,
            model_reference_pipeline=cfg.model_reference_pipeline,
            auto_pipeline=cfg.auto_pipeline,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid model configuration: {exc}") from exc
    cfg.served_model_name = served_names
    cfg.model_reference_pipeline = reference_pipeline

    logger.info(
        f"Effective config: load_model={cfg.load_model} dev_mode={cfg.load_model is False} "
        f"auto_pipeline={cfg.auto_pipeline} auto_type={cfg.auto_type} "
        f"mode={cfg.mode} cpu_offload={cfg.cpu_offload} "
        f"dist_inference={cfg.dist_inference} block_request={cfg.block_request} "
        f"image_dir={cfg.image_dir or 'system-temp'} public_url={cfg.public_url or 'request-host'}"
    )
    if cfg.served_model_name:
        logger.info(f"Served model names: {', '.join(cfg.served_model_name)}")
    if cfg.model_reference_pipeline:
        logger.info(
            f"Reference pipeline: {cfg.model_reference_pipeline} "
            f"(effective model: {cfg.effective_model})"
        )
    logger.info(f"Loading model: {cfg.model_name}")

    if cfg.load_model is False:
        logger.warning(
            "Dev mode active (load_model=false): model loading is skipped and API "
            "responses are synthetic. Run with --load-model to load the model."
        )
        return

    conf_lora = _load_lora_conf(cfg)

    if cfg.model_name in VIDEO_MODELS:
        model_pipeline, request_pipe, initializer = _load_video_pipeline(cfg)
    elif cfg.dist_inference:
        model_pipeline, request_pipe, initializer, batch_pipeline, worker_manager, _ = _load_distributed_pipeline(cfg)
    else:
        model_pipeline, request_pipe, initializer, batch_pipeline = _load_single_pipeline(cfg, conf_lora)


logger.info("Loading the model...")
try:
    load_models()
except Exception as exc:
    logger.error(f"Failed to initialize models: {exc}")
    raise

@asynccontextmanager
async def lifespan(app: FastAPI):
    global video_task_gen

    app.state.total_requests = 0
    app.state.active_inferences = 0
    app.state.metrics_lock = asyncio.Lock()
    app.state.inference_condition = asyncio.Condition(app.state.metrics_lock)
    app.state.config = await load_config_app()
    app.state.dev_mode = cfg.load_model is False
    app.state.MODEL_INITIALIZER = initializer
    app.state.MODEL_PIPELINE = model_pipeline
    app.state.REQUEST_PIPE = request_pipe
    app.state.PIPELINE_LOCK = pipeline_lock
    app.state.BATCH_PIPELINE = batch_pipeline
    app.state.WORKER_MANAGER = worker_manager
    app.state.model = cfg.model_name
    app.state.load_model = cfg.load_model
    app.state.utils_app = Utils(image_dir=cfg.image_dir)

    vt_pipeline = (
        model_pipeline if cfg.model_name in ("ltx-2", "ltx-2.3", "ltx-2.5", "minimax-h3")
        else getattr(model_pipeline, "pipeline", Any)
    ) if cfg.model_name in VIDEO_MODELS else Any

    video_task_gen = VideoTaskGeneration(pipeline=vt_pipeline, max_concurrent_tasks=1, enable_queue=False)
    await video_task_gen.start()

    if app.state.dev_mode:
        app.state.model_loaded = False
    elif cfg.model_name in VIDEO_MODELS:
        app.state.model_loaded = model_pipeline is not None
    else:
        app.state.model_loaded = batch_pipeline is not None and initializer is not None

    if batch_pipeline is not None:
        await batch_pipeline.start()
        logger.info("batch_pipeline started")

    async def metrics_loop():
        try:
            while True:
                async with app.state.metrics_lock:
                    total, active = app.state.total_requests, app.state.active_inferences
                vram = ""
                if torch.cuda.is_available():
                    try:
                        for i in range(torch.cuda.device_count()):
                            a = torch.cuda.memory_allocated(i) / 1024**3
                            r = torch.cuda.memory_reserved(i) / 1024**3
                            t = torch.cuda.get_device_properties(i).total_memory / 1024**3
                            vram += (f" vram_allocated={a:.2f}GB vram_reserved={r:.2f}GB vram_total={t:.2f}GB"
                                     if not cfg.dist_inference
                                     else f" gpu{i}_allocated={a:.2f}GB gpu{i}_reserved={r:.2f}GB")
                    except Exception as e:
                        logger.error(f"Error retrieving VRAM: {e}")
                        vram = " vram=error"
                else:
                    vram = " vram=no_gpu"

                logger.info(f"[METRICS] total_requests={total} active_inferences={active}{vram}")
                if batch_pipeline is not None:
                    logger.info(f"\n [STATS] {batch_pipeline.get_stats_text()}")
                await asyncio.sleep(5)
        except asyncio.CancelledError:
            raise

    app.state.metrics_task = asyncio.create_task(metrics_loop())

    try:
        yield
    finally:
        app.state.metrics_task.cancel()
        try:
            await app.state.metrics_task
        except asyncio.CancelledError:
            pass

        for task, coro in [
            (video_task_gen, lambda: video_task_gen.stop()),
            (batch_pipeline,  lambda: batch_pipeline.stop()),
        ]:
            if task:
                try:
                    await coro()
                except Exception as e:
                    logger.warning(f"Shutdown error: {e}")

        if worker_manager:
            try:
                await run_in_threadpool(worker_manager.stop)
            except Exception as e:
                logger.warning(f"Worker stop error: {e}")

        for obj, attr in [(model_pipeline, "stop"), (model_pipeline, "close")]:
            fn = getattr(obj, attr, None)
            if callable(fn):
                try:
                    await run_in_threadpool(fn)
                except Exception as e:
                    logger.warning(f"Pipeline shutdown error: {e}")
                break

        logger.info("Lifespan shutdown complete")


package_dir  = pathlib.Path(__file__).parent.absolute()
templates    = Jinja2Templates(directory=os.path.join(package_dir, "templates"))

app = FastAPI(title="Aquiles-Image", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(package_dir, "static")), name="static")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(StarletteHTTPException)
async def openai_http_exception_handler(request: Request, exc: StarletteHTTPException):
    if cfg.allow_users and exc.status_code == 401:
        return RedirectResponse(url=f"/login?next={request.url.path}", status_code=302)
    detail = exc.detail
    error_type = None
    param = None
    code = None
    if isinstance(detail, dict):
        message = str(detail.get("message") or detail.get("detail") or status_message(exc.status_code))
        error_type = detail.get("type")
        param = detail.get("param")
        code = detail.get("code")
    elif detail is None or detail == "":
        message = status_message(exc.status_code)
    else:
        message = str(detail)
    return openai_error_response(
        exc.status_code,
        message,
        error_type=error_type,
        param=param,
        code=code,
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def openai_validation_exception_handler(request: Request, exc: RequestValidationError):
    message, param = format_validation_errors(exc.errors())
    return openai_error_response(400, message, param=param, code="invalid_request")


@app.exception_handler(Exception)
async def openai_unhandled_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    return openai_error_response(500, "Internal server error")


@app.middleware("http")
async def count_requests_middleware(request: Request, call_next):
    async with app.state.metrics_lock:
        app.state.total_requests += 1
    response = await call_next(request)
    if getattr(app.state, "dev_mode", False):
        response.headers["X-Aquiles-Dev-Mode"] = "true"
    return response

def _cleanup_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.ipc_collect()
    gc.collect()


async def _acquire_inference_slot():
    if not cfg.block_request:
        async with app.state.metrics_lock:
            if app.state.active_inferences >= cfg.max_concurrent_infer:
                raise HTTPException(429)
            app.state.active_inferences += 1
        return

    condition = app.state.inference_condition
    async with condition:
        try:
            await asyncio.wait_for(
                condition.wait_for(
                    lambda: app.state.active_inferences < cfg.max_concurrent_infer
                ),
                timeout=600.0,
            )
        except asyncio.TimeoutError:
            raise HTTPException(503, "Timed out waiting for an inference slot")
        app.state.active_inferences += 1


async def _release_inference_slot():
    condition = app.state.inference_condition
    async with condition:
        app.state.active_inferences = max(0, app.state.active_inferences - 1)
        condition.notify_all()

@app.post("/v1/images/generations", response_model=ImagesResponse, tags=["Generation"],
          dependencies=[Depends(verify_api_key)], operation_id="create_image_v1")
@app.post("/images/generations", response_model=ImagesResponse, tags=["Generation"],
          dependencies=[Depends(verify_api_key)], operation_id="create_image")
async def create_image(input_r: CreateImageRequest, request: Request):
    utils_app = app.state.utils_app
    base_url = _request_base_url(request)
    response_format = input_r.response_format or "url"
    output_format   = input_r.output_format   or "png"
    quality         = input_r.quality         or "auto"
    background      = input_r.background      or "auto"
    n               = input_r.n or 1
    output_compression = input_r.output_compression
    h, w, size      = parse_size(input_r.size)

    _resolve_requested_model(input_r.model)
    effective_model = cfg.effective_model

    if app.state.dev_mode:
        logger.info("[DEV MODE] Generating mock response")
        data = create_dev_mode_response(DEV_MODE_IMAGE_PATH, DEV_MODE_IMAGE_URL,
                                        n=n, response_format=response_format,
                                        output_format=output_format, base_url=base_url,
                                        size=size, quality=quality, background=background,
                                        output_compression=output_compression,
                                        utils_app=utils_app)
        data["data"] = [Image(**i) for i in data["data"]]
        return ImagesResponse(**data)

    logger.info(f"{input_r.prompt[:50]} - num_images_per_prompt: {n}")

    submit_kwargs: dict[str, Any] = dict(
        prompt=input_r.prompt,
        height=h, width=w,
        num_inference_steps=cfg.steps or default_num_inference_steps(),
        device=None if cfg.dist_inference else (initializer.device if initializer else "cuda"),
        timeout=600.0,
        num_images_per_prompt=n,
        seed=cfg.seed,
    )
    if effective_model not in [
        ImageModel.FLUX_2_KLEIN_9B_KV, ImageModel.QWEN_IMAGE_2_1, ImageModel.IDEOGRAM4_6,
    ]:
        submit_kwargs["guidance_scale"] = cfg.guidance_scale if cfg.guidance_scale is not None else 4

    await _acquire_inference_slot()
    try:
        images = await batch_pipeline.submit(**submit_kwargs)
    except asyncio.TimeoutError:
        logger.error("Request timed out")
        raise HTTPException(504, "Request timed out")
    except Exception as e:
        logger.error(f"Error during inference: {e}")
        raise HTTPException(500, f"Error in processing: {e}")
    finally:
        await _release_inference_slot()
        _cleanup_gpu()

    return await run_in_threadpool(
        build_images_response,
        DummyOutput(images), utils_app, response_format, output_format,
        size, quality, background, base_url,
        output_compression=output_compression,
    )


MAX_EDIT_IMAGES = 16
_EDIT_QUALITIES = {"standard", "hd", "low", "medium", "high", "xhigh", "max", "auto"}
_EDIT_BACKGROUNDS = {"transparent", "opaque", "auto"}
_EDIT_OUTPUT_FORMATS = ("png", "jpeg", "webp")


@dataclass
class _ImageEditParams:
    prompt: str
    model: Optional[str] = None
    n: int = 1
    size: str = "1024x1024"
    response_format: str = "url"
    output_format: str = "png"
    output_compression: Optional[int] = None
    quality: str = "auto"
    background: Optional[str] = None
    input_fidelity: Optional[str] = None
    user: Optional[str] = None
    stream: bool = False
    partial_images: Optional[int] = None


def _finalize_edit_params(params: _ImageEditParams) -> _ImageEditParams:
    output_format = (params.output_format or "png").lower()
    if output_format == "jpg":
        output_format = "jpeg"
    if output_format not in _EDIT_OUTPUT_FORMATS:
        raise api_error(400, "output_format must be one of: png, jpeg, webp",
                        param="output_format", code="invalid_value")
    params.output_format = output_format

    params.response_format = params.response_format or "url"
    if params.response_format not in ("url", "b64_json"):
        raise api_error(400, "response_format must be one of: url, b64_json",
                        param="response_format", code="invalid_value")

    params.quality = params.quality or "auto"
    if params.quality not in _EDIT_QUALITIES:
        raise api_error(
            400,
            f"Invalid quality '{params.quality}'. Must be one of: {', '.join(sorted(_EDIT_QUALITIES))}",
            param="quality",
            code="invalid_value",
        )
    if params.background is not None and params.background not in _EDIT_BACKGROUNDS:
        raise api_error(400, "background must be one of: transparent, opaque, auto",
                        param="background", code="invalid_value")
    if params.input_fidelity is not None and params.input_fidelity not in ("high", "low"):
        raise api_error(400, "input_fidelity must be one of: high, low",
                        param="input_fidelity", code="invalid_value")

    params.n = params.n or 1
    if not 1 <= params.n <= 10:
        raise api_error(400, "n must be between 1 and 10", param="n", code="invalid_value")
    if params.partial_images is not None and not 0 <= params.partial_images <= 3:
        raise api_error(400, "partial_images must be between 0 and 3",
                        param="partial_images", code="invalid_value")
    if params.output_compression is not None and not 0 <= params.output_compression <= 100:
        raise api_error(400, "output_compression must be between 0 and 100",
                        param="output_compression", code="invalid_value")
    params.size = params.size or "auto"
    return params


def _form_str(form, name: str) -> Optional[str]:
    raw = form.get(name)
    if raw is None or isinstance(raw, StarletteUploadFile):
        return None
    return str(raw)


def _form_int(form, name: str, default: Optional[int], minimum: Optional[int] = None,
              maximum: Optional[int] = None) -> Optional[int]:
    raw = _form_str(form, name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise api_error(400, f"Invalid value for '{name}': must be an integer.",
                        param=name, code="invalid_value")
    if minimum is not None and value < minimum:
        raise api_error(400, f"Invalid value for '{name}': must be >= {minimum}.",
                        param=name, code="invalid_value")
    if maximum is not None and value > maximum:
        raise api_error(400, f"Invalid value for '{name}': must be <= {maximum}.",
                        param=name, code="invalid_value")
    return value


def _form_bool(form, name: str, default: bool = False) -> bool:
    raw = _form_str(form, name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    raise api_error(400, f"Invalid value for '{name}': must be a boolean.",
                    param=name, code="invalid_value")


async def _parse_edit_multipart(request: Request) -> tuple[_ImageEditParams, list[bytes]]:
    try:
        form = await request.form()
    except Exception as exc:
        raise api_error(400, f"Invalid multipart form data: {exc}", code="invalid_request")

    uploads = []
    for field in ("image", "image[]"):
        for value in form.getlist(field):
            if not isinstance(value, StarletteUploadFile):
                raise api_error(400, f"Field '{field}' must be an image file.",
                                param=field, code="invalid_value")
            uploads.append(value)
    if not uploads:
        raise api_error(400, "At least one image is required.",
                        param="image", code="missing_required_parameter")
    if len(uploads) > MAX_EDIT_IMAGES:
        raise api_error(400, f"Maximum {MAX_EDIT_IMAGES} images allowed.",
                        param="image", code="invalid_value")
    raw_images = [await upload.read() for upload in uploads]

    prompt = _form_str(form, "prompt")
    if prompt is None:
        raise api_error(400, "Missing required parameter: 'prompt'",
                        param="prompt", code="missing_required_parameter")
    if len(prompt) > 32000:
        raise api_error(400, "prompt must be at most 32000 characters.",
                        param="prompt", code="invalid_value")

    if form.get("mask") is not None:
        logger.warning("image edit 'mask' is not applied by the current pipelines; ignoring mask")
    if form.get("markup") is not None:
        logger.warning("image edit 'markup' is not applied by the current pipelines; ignoring markup")

    params = _ImageEditParams(
        prompt=prompt,
        model=_form_str(form, "model") or None,
        n=_form_int(form, "n", 1, 1, 10),
        size=_form_str(form, "size") or "1024x1024",
        response_format=_form_str(form, "response_format") or "url",
        output_format=_form_str(form, "output_format") or "png",
        output_compression=_form_int(form, "output_compression", None, 0, 100),
        quality=_form_str(form, "quality") or "auto",
        background=_form_str(form, "background") or None,
        input_fidelity=_form_str(form, "input_fidelity") or None,
        user=_form_str(form, "user") or None,
        stream=_form_bool(form, "stream", False),
        partial_images=_form_int(form, "partial_images", None, 0, 3),
    )
    _finalize_edit_params(params)
    return params, raw_images


async def _parse_edit_json(request: Request) -> tuple[_ImageEditParams, list[ImageRefParam]]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise api_error(400, f"Invalid JSON body: {exc}", code="invalid_request")
    if not isinstance(payload, dict):
        raise api_error(400, "Request body must be a JSON object.", code="invalid_request")
    try:
        body = EditImageBodyJsonParam.model_validate(payload)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None

    if not body.images:
        if body.previous_request_id:
            raise api_error(400, "previous_request_id is not supported; supply 'images' with image_url entries.",
                            param="images", code="unsupported_parameter")
        raise api_error(400, "Missing required parameter: 'images'",
                        param="images", code="missing_required_parameter")
    for idx, ref in enumerate(body.images):
        validate_image_ref(ref, f"images[{idx}]")
    if body.mask is not None:
        logger.warning("image edit 'mask' is not applied by the current pipelines; ignoring mask")
    if body.markup is not None:
        logger.warning("image edit 'markup' is not applied by the current pipelines; ignoring markup")

    params = _ImageEditParams(
        prompt=body.prompt,
        model=body.model,
        n=body.n or 1,
        size=body.size or "auto",
        response_format=body.response_format or "url",
        output_format=body.output_format or "png",
        output_compression=body.output_compression,
        quality=body.quality or "auto",
        background=body.background,
        input_fidelity=body.input_fidelity,
        user=body.user,
        stream=bool(body.stream),
        partial_images=body.partial_images,
    )
    _finalize_edit_params(params)
    return params, body.images


def _decode_edit_images(raw_images: list[bytes]) -> list[PILImage.Image]:
    images_pil = []
    try:
        for idx, content in enumerate(raw_images):
            img = PILImage.open(io.BytesIO(content))
            img.load()
            if img.mode != "RGB":
                img = img.convert("RGB")
            images_pil.append(img)
            logger.info(f"Image {idx + 1}/{len(raw_images)}: {img.size}, mode: {img.mode}")
    except Exception as exc:
        raise api_error(400, f"Invalid image file: {exc}", code="invalid_image")
    return images_pil


@app.post("/v1/images/edits", response_model=ImagesResponse, tags=["Edit"],
          dependencies=[Depends(verify_api_key)], operation_id="edit_image_v1")
@app.post("/images/edits", response_model=ImagesResponse, tags=["Edit"],
          dependencies=[Depends(verify_api_key)], operation_id="edit_image")
async def create_image_edit(request: Request):
    content_type = request.headers.get("content-type", "").lower()
    raw_image_refs: list[ImageRefParam] = []
    raw_images: list[bytes] = []

    if "application/json" in content_type or content_type.split(";")[0].strip().endswith("+json"):
        params, raw_image_refs = await _parse_edit_json(request)
        image_count = len(raw_image_refs)
    elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        params, raw_images = await _parse_edit_multipart(request)
        image_count = len(raw_images)
    else:
        raise api_error(415, "Content-Type must be application/json or multipart/form-data.",
                        code="invalid_request")

    requested_model = params.model
    model = _resolve_requested_model(requested_model)
    effective_model = cfg.effective_model
    requested_label = normalize_model_name(requested_model) or model

    if image_count > 1 and effective_model in [ImageModel.FLUX_1_KONTEXT_DEV, ImageModel.QWEN_IMAGE_EDIT_BASE]:
        raise api_error(400, f"Model {requested_label} only supports a single input image.",
                        param="images", code="invalid_value")

    edit_models = EDIT_SUPPORTED_MODELS | ({model} if cfg.auto_pipeline and cfg.auto_type == "i2i" else set())
    if effective_model not in edit_models:
        raise api_error(500, "Model not available", code="model_not_available")

    utils_app       = app.state.utils_app
    base_url        = _request_base_url(request)
    response_format = params.response_format
    output_format   = params.output_format
    quality         = params.quality
    background      = params.background
    n               = params.n
    h, w, size      = parse_size(params.size)

    if app.state.dev_mode:
        logger.info("[DEV MODE] Generating mock edit response")
        data = create_dev_mode_response(DEV_MODE_IMAGE_PATH, DEV_MODE_IMAGE_URL,
                                        n=n, response_format=response_format,
                                        output_format=output_format, base_url=base_url,
                                        size=size, quality=quality, background=background or "auto",
                                        output_compression=params.output_compression,
                                        utils_app=utils_app)
        data["data"] = [Image(**i) for i in data["data"]]
        return ImagesResponse(**data)

    if raw_image_refs:
        raw_images = list(await asyncio.gather(*[
            read_image_ref(ref, f"images[{idx}]") for idx, ref in enumerate(raw_image_refs)
        ]))

    images_pil = await run_in_threadpool(_decode_edit_images, raw_images)
    image_to_use = images_pil[0] if len(images_pil) == 1 else images_pil

    if params.input_fidelity == "high":
        gd = 5.0
    elif params.input_fidelity == "low":
        gd = 2.0
    else:
        gd = 3.5 if effective_model in [ImageModel.FLUX_1_KONTEXT_DEV, ImageModel.FLUX_2_4BNB,
                                        ImageModel.FLUX_2, ImageModel.FLUX_2_KLEIN_4B,
                                        ImageModel.FLUX_2_KLEIN_9B] else 7.5

    submit_kwargs: dict[str, Any] = dict(
        prompt=params.prompt,
        image=image_to_use,
        height=h, width=w,
        num_inference_steps=cfg.steps or default_num_inference_steps(),
        device=None if cfg.dist_inference else (initializer.device if initializer else "cuda"),
        timeout=600.0,
        output_type="pil",
        num_images_per_prompt=n,
        use_glm=effective_model == ImageModel.GLM,
        seed=cfg.seed,
    )
    if effective_model not in [
        ImageModel.FLUX_2_KLEIN_9B_KV, ImageModel.QWEN_IMAGE_2_1, ImageModel.IDEOGRAM4_6,
    ]:
        submit_kwargs["guidance_scale"] = cfg.guidance_scale if cfg.guidance_scale is not None else gd

    skip_size = effective_model == ImageModel.FLUX_1_KONTEXT_DEV

    await _acquire_inference_slot()
    try:
        result = await batch_pipeline.submit(**submit_kwargs)
    except Exception as e:
        logger.error(f"Error during inference: {e}")
        raise HTTPException(500, f"Error in processing: {e}")
    finally:
        await _release_inference_slot()
        _cleanup_gpu()

    return await run_in_threadpool(
        build_images_response,
        DummyOutput(result), utils_app, response_format, output_format,
        size, quality, background, base_url, skip_size=skip_size,
        output_compression=params.output_compression,
    )


@app.get("/v1/images/{filename}", tags=["Download Images"], operation_id="serve_image_v1")
@app.get("/images/{filename}", tags=["Download Images"], operation_id="serve_image")
async def serve_image(filename: str):
    path = os.path.join(app.state.utils_app.image_dir, filename)
    if not os.path.isfile(path):
        raise HTTPException(404, "Image not found")
    ext = os.path.splitext(filename)[1].lower()
    media_type = IMAGE_MEDIA_TYPES.get(ext, "application/octet-stream")
    return FileResponse(path, media_type=media_type)


@app.get("/v1/models", response_model=ListModelsResponse,
         dependencies=[Depends(verify_api_key)], tags=["Models"], operation_id="models_v1")
@app.get("/models", response_model=ListModelsResponse,
         dependencies=[Depends(verify_api_key)], tags=["Models"], operation_id="models")
async def get_models():
    public_ids = public_model_names(cfg.model_name, cfg.served_model_name)
    created = int(datetime.now().timestamp())
    return ListModelsResponse(
        object="list",
        data=[Model(id=model_id, object="model",
                    created=created, owned_by="Aquiles-ai") for model_id in public_ids]
    )

@app.get("/v1/configs", response_model=ServerConfigs, dependencies=[Depends(verify_api_key)], tags=["Configs"], operation_id="get_configs_v1")
async def get_configs():
    from importlib.metadata import version as _pkg_version

    def _pkg(name: str) -> Optional[str]:
        try:
            return _pkg_version(name)
        except Exception:
            return None

    return ServerConfigs(
        model_name=cfg.model_name,
        model_reference_pipeline=cfg.model_reference_pipeline,
        served_model_name=list(cfg.served_model_name),
        load_model=cfg.load_model,
        dev_mode=bool(getattr(app.state, "dev_mode", False)),
        model_loaded=bool(getattr(app.state, "model_loaded", False)),
        pipeline="video" if cfg.model_name in VIDEO_MODELS else "image",
        auto_pipeline=cfg.auto_pipeline,
        auto_type=cfg.auto_type,
        device_map_flux2=cfg.device_map_flux2,
        dist_inference=cfg.dist_inference,
        max_concurrent_infer=cfg.max_concurrent_infer,
        block_request=cfg.block_request,
        steps=cfg.steps,
        guidance_scale=cfg.guidance_scale,
        seed=cfg.seed,
        load_lora=cfg.load_lora,
        max_batch_size=cfg.max_batch_size,
        batch_timeout=cfg.batch_timeout,
        worker_sleep=cfg.worker_sleep,
        mode=cfg.mode,
        cpu_offload=cfg.cpu_offload,
        cpu_offload_active=bool(getattr(getattr(initializer, "pipeline", None), "cpu_offload_enabled", False)),
        inductor_cache_dir=cfg.inductor_cache_dir,
        ai_compiler_cache_key=cfg.ai_compiler_cache_key,
        image_dir=cfg.image_dir,
        public_url=cfg.public_url,
        hyperkernels=cfg.hyperkernels,
        hyperkernels_max_num_seqs=cfg.hyperkernels_max_num_seqs,
        hyperkernels_max_num_images=cfg.hyperkernels_max_num_images,
        hyperkernels_max_num_pixels=cfg.hyperkernels_max_num_pixels,
        hyperkernels_delay_ms=cfg.hyperkernels_delay_ms,
        hyperkernels_fusion_window_ms=cfg.hyperkernels_fusion_window_ms,
        hyperkernels_text_fusion_window_ms=cfg.hyperkernels_text_fusion_window_ms,
        hyperkernels_coalesce_text_encoder=cfg.hyperkernels_coalesce_text_encoder,
        hyperkernels_embedding_cache_size=cfg.hyperkernels_embedding_cache_size,
        hyperkernels_vae_decode_overlap=cfg.hyperkernels_vae_decode_overlap,
        versions={
            "aquiles_image": _pkg("aquiles-image"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "diffusers": _pkg("diffusers"),
        },
    )


@app.get("/v1/model/type", operation_id="get_type_model_v1")
@app.get("/model/type", operation_id="get_type_model")
async def get_type_model():
    if cfg.auto_pipeline:
        type_model = "Image" if cfg.auto_type == "t2i" else "Edit"
    elif cfg.model_name.startswith("gguf:"):
        type_model = "Hybrid"
    else:
        type_model = await getTypeModel(cfg.effective_model)
    return {"type": type_model}


def _require_video_model():
    if cfg.model_name not in VIDEO_MODELS:
        raise HTTPException(503, f"Model '{cfg.model_name}' does not generate videos.")


@app.post("/v1/videos", response_model=VideoResource,
          dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="create_video_v1")
@app.post("/videos", response_model=VideoResource,
          dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="create_video")
async def create_video(request: Request):
    content_type = request.headers.get("content-type", "")
    MODELS_WITH_IMAGE = [VideoModels.LTX_2, VideoModels.LTX_2_3, VideoModels.LTX_2_5, VideoModels.MINIMAX_H3]
    pil_image = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        input_r = CreateVideoBody(
            model=form.get("model", "sora-2"), prompt=form.get("prompt"),
            size=form.get("size"), seconds=form.get("seconds"),
            quality=form.get("quality", VideoQuality.standard),
        )
        resolved_video_model = resolve_requested_model(
            input_r.model, cfg.model_name, cfg.served_model_name
        )
        if resolved_video_model is not None:
            input_r.model = resolved_video_model
        ref = form.get("input_reference")
        if ref is not None:
            if input_r.model not in MODELS_WITH_IMAGE:
                raise HTTPException(400, f"'{input_r.model}' does not support input_reference.")
            if ref.content_type not in ("image/jpeg", "image/png", "image/webp"):
                raise HTTPException(400, "Unsupported image format.")
            pil_image = PILImage.open(io.BytesIO(await ref.read()))
    else:
        input_r = CreateVideoBody(**(await request.json()))
        resolved_video_model = resolve_requested_model(
            input_r.model, cfg.model_name, cfg.served_model_name
        )
        if resolved_video_model is not None:
            input_r.model = resolved_video_model

    if app.state.dev_mode:
        return create_dev_mode_video_response(model=input_r.model, prompt=input_r.prompt,
                                              size=input_r.size, seconds=input_r.seconds,
                                              quality=input_r.quality, status="processing", progress=50)
    _require_video_model()
    try:
        return await video_task_gen.create_task(input_r, pil_image)
    except Exception as e:
        logger.error(f"Error creating video task: {e}")
        raise HTTPException(503, str(e))


@app.get("/v1/videos/{video_id}", response_model=VideoResource,
         dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="get_video_v1")
@app.get("/videos/{video_id}", response_model=VideoResource,
         dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="get_video")
async def get_video(video_id: str):
    if app.state.dev_mode:
        return create_dev_mode_video_response(model="sora-2", prompt="Mock", status="completed", progress=100)
    _require_video_model()
    video = await video_task_gen.get_task(video_id)
    if not video:
        raise HTTPException(404, "Video not found")
    return video


@app.get("/v1/videos", response_model=VideoListResource,
         dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="list_videos_v1")
@app.get("/videos", response_model=VideoListResource,
         dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="list_videos")
async def list_videos(limit: int = 20, after: Optional[str] = None):
    if app.state.dev_mode:
        mock = create_dev_mode_video_response(model="sora-2", prompt="Mock", status="completed", progress=100)
        return VideoListResource(data=[mock], object="list", has_more=False,
                                 first_id=mock.id, last_id=mock.id)
    _require_video_model()
    videos, has_more = await video_task_gen.list_tasks(limit, after)
    return VideoListResource(data=videos, object="list", has_more=has_more,
                             first_id=videos[0].id if videos else None,
                             last_id=videos[-1].id if videos else None)


@app.delete("/v1/videos/{video_id}", response_model=DeletedVideoResource,
            dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="delete_video_v1")
@app.delete("/videos/{video_id}", response_model=DeletedVideoResource,
            dependencies=[Depends(verify_api_key)], tags=["Video APIs"], operation_id="delete_video")
async def delete_video(video_id: str):
    if app.state.dev_mode:
        return DeletedVideoResource(id=video_id, object="video.deleted", deleted=True)
    _require_video_model()
    if not await video_task_gen.delete_task(video_id):
        raise HTTPException(404, "Video not found")
    return DeletedVideoResource(id=video_id, object="video.deleted", deleted=True)


@app.get("/v1/videos/{video_id}/content", tags=["Video APIs"], operation_id="get_video_content_v1")
@app.get("/videos/{video_id}/content", tags=["Video APIs"], operation_id="get_video_content")
async def get_video_content(video_id: str):
    _require_video_model()
    path = await video_task_gen.get_path_video(video_id)
    return FileResponse(path, media_type="video/mp4")


@app.get("/v1/stats", dependencies=[Depends(verify_api_key)], tags=["Stats APIs"], operation_id="get_stats_v1")
@app.get("/stats", dependencies=[Depends(verify_api_key)], tags=["Stats APIs"], operation_id="get_stats")
async def get_stats():
    if app.state.dev_mode:
        return {"mode": "single-device", "total_requests": 150, "total_batches": 42,
                "total_images": 180, "queued": 3, "completed": 147, "failed": 0,
                "processing": True, "available": False}
    if cfg.model_name in VIDEO_MODELS:
        return await video_task_gen.get_stats()
    return await batch_pipeline.get_stats()


@app.get("/v1/health", tags=["Stats APIs"], operation_id="health_v1")
@app.get("/health", tags=["Stats APIs"], operation_id="health")
async def health_check():
    dev_mode = bool(getattr(app.state, "dev_mode", False))
    model_loaded = bool(getattr(app.state, "model_loaded", False))
    if dev_mode:
        status = "dev"
    elif model_loaded:
        status = "ok"
    else:
        status = "error"

    health: dict[str, Any] = {
        "status": status,
        "model": cfg.model_name,
        "model_reference_pipeline": cfg.model_reference_pipeline,
        "served_model_name": list(cfg.served_model_name),
        "pipeline": "video" if cfg.model_name in VIDEO_MODELS else "image",
        "mode": "video" if cfg.model_name in VIDEO_MODELS else ("distributed" if cfg.dist_inference else "single-device"),
        "dev_mode": dev_mode,
        "model_loaded": model_loaded,
        "timestamp": int(time.time()),
    }
    if dev_mode:
        health["warning"] = "Dev mode active: model is not loaded and responses are synthetic"

    if torch.cuda.is_available():
        try:
            health["devices"] = [
                {
                    "id": f"cuda:{i}",
                    "name": torch.cuda.get_device_name(i),
                    "vram_total_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
                    "vram_free_gb": round((torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_allocated(i)) / 1024**3, 2),
                }
                for i in range(torch.cuda.device_count())
            ]
        except Exception as e:
            logger.error(f"Error retrieving GPU info in health check: {e}")
            health["devices"] = "error"
    else:
        health["devices"] = []

    code = 200 if status in ("ok", "dev") else 503
    return JSONResponse(content=health, status_code=code)


# Playground

if cfg.allow_users:
    @app.post("/token", tags=["HTML Helper"])
    async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
        if not await authenticate_user(form_data.username, form_data.password):
            raise HTTPException(401, "Invalid username or password")
        token = await create_access_token(form_data.username,
                                          timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
        resp = RedirectResponse(url="/", status_code=302)
        resp.set_cookie(key="access_token", value=f"Bearer {token}", httponly=True)
        return resp

    @app.get("/login", response_class=HTMLResponse, tags=["HTML"])
    async def login(request: Request):
        return templates.TemplateResponse(request=request, name="login.html")

    @app.get("/", response_class=HTMLResponse, tags=["HTML"])
    async def home(request: Request, user: str = Depends(get_current_user)):
        config_data = app.state.config
        keys = [k for k in config_data.get("allows_api_keys", []) if k and k.strip()]
        return templates.TemplateResponse(
            request=request, name="index.html",
            context={"api_key": keys[0] if keys else "EMPTY"}
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("AQUILES_HOST", "0.0.0.0"),
        port=int(os.getenv("AQUILES_PORT", "5500")),
    )