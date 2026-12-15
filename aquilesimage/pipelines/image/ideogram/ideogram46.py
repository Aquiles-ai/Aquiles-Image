import inspect
import logging

import torch
from PIL import Image as PILImage

from aquilesimage.models import BasePipeline, LoRAConfig
from aquilesimage.runtime import loadLoRA
from aquilesimage.utils import setup_colored_logger

logger_p = setup_colored_logger("Aquiles-Image-Pipelines", logging.DEBUG)

_IDEOGRAM46_AVAILABLE = False
try:
    from diffusers import Ideogram46Pipeline
    _IDEOGRAM46_AVAILABLE = True
except ImportError as e:
    logger_p.info(f"Ideogram46Pipeline is not available in this diffusers version: {e}")

try:
    from diffusers.utils import is_opencv_available
except ImportError:
    def is_opencv_available() -> bool:
        return False


def _prompt_count(prompt) -> int:
    if isinstance(prompt, str) or prompt is None:
        return 1
    try:
        return max(len(prompt), 1)
    except TypeError:
        return 1


def _reference_images_from_payload(payload, prompt) -> list[list[PILImage.Image]]:
    n_prompts = _prompt_count(prompt)
    if isinstance(payload, PILImage.Image):
        return [[payload]]
    if not isinstance(payload, (list, tuple)):
        raise TypeError("`image` must be a PIL image or a list of PIL images.")
    items = list(payload)
    if not items:
        return [[] for _ in range(n_prompts)]
    if all(isinstance(item, (list, tuple)) for item in items):
        if n_prompts == 1:
            return [[image for group in items for image in group]]
        return [list(item) for item in items]
    if not all(isinstance(item, PILImage.Image) for item in items):
        raise TypeError("`image` must be a PIL image or a list of PIL images.")
    if n_prompts == 1:
        return [items]
    if len(items) % n_prompts != 0:
        raise ValueError(
            f"Cannot split {len(items)} reference image(s) across {n_prompts} prompts; "
            "pass `reference_images` as one list per prompt."
        )
    chunk = len(items) // n_prompts
    return [items[i * chunk:(i + 1) * chunk] for i in range(n_prompts)]


if _IDEOGRAM46_AVAILABLE:
    class Ideogram46PipelineAquiles(Ideogram46Pipeline):
        """Ideogram 4.6 pipeline that maps Aquiles-Image `image` payloads to `reference_images`."""

        def __call__(self, *args, **kwargs):
            if args:
                sig = inspect.signature(Ideogram46Pipeline.__call__)
                params = list(sig.parameters.keys())[1:]  # skip 'self'
                for i, val in enumerate(args):
                    if i < len(params):
                        kwargs.setdefault(params[i], val)
                args = ()

            image = kwargs.pop("image", None)
            images = kwargs.pop("images", None)
            reference_images = kwargs.get("reference_images")

            payload = reference_images
            if payload is None:
                payload = images if images is not None else image
            if payload is None:
                reference_images = [[] for _ in range(_prompt_count(kwargs.get("prompt")))]
            else:
                reference_images = _reference_images_from_payload(payload, kwargs.get("prompt"))
            kwargs["reference_images"] = reference_images

            # Restore unchanged pixels on same-size edits when opencv-python is available.
            has_references = any(reference_images)
            kwargs.setdefault("snapback", has_references and is_opencv_available())
            return super().__call__(**kwargs)
else:
    Ideogram46PipelineAquiles = None


class PipelineIdeogram46(BasePipeline):
    def __init__(self, model_path: str | None = None, dist_inf: bool = False,
                load_lora: bool = False, conf_lora: LoRAConfig | None = None):
        self.model_name = model_path
        self.pipeline = None
        self.dist_inf = dist_inf
        self.load_lora = load_lora
        self.conf_lora = conf_lora

    def start(self):
        if Ideogram46PipelineAquiles is None:
            raise ImportError(
                "Ideogram46Pipeline is not available in this diffusers version. "
                "Install diffusers from main and transformers>=5.18.0."
            )
        if not torch.cuda.is_available():
            raise ValueError("CUDA not available")

        try:
            torch._inductor.config.conv_1x1_as_mm = True
            torch._inductor.config.coordinate_descent_tuning = True
            torch._inductor.config.epilogue_fusion = False
            torch._inductor.config.coordinate_descent_check_all_directions = True
            torch._inductor.config.max_autotune_gemm = True
            torch._inductor.config.max_autotune_gemm_backends = "TRITON,ATEN"
            torch._inductor.config.triton.cudagraphs = False
        except Exception as e:
            logger_p.error(f"torch_opt failed: {str(e)}")

        logger_p.info("Loading Ideogram 4.6 pipeline...")

        self.pipeline = Ideogram46PipelineAquiles.from_pretrained(
            self.model_name,
            dtype=torch.bfloat16,
        ).to("cuda")

        if self.load_lora:
            loadLoRA(self.pipeline, self.conf_lora)

        if is_opencv_available():
            logger_p.info("Snapback enabled for same-size edits")
        else:
            logger_p.info("Snapback disabled (opencv-python is not installed)")

        self.optimization()

    def optimization(self):
        try:
            logger_p.info("Channels last memory format enabled")
            self.pipeline.transformer.to(memory_format=torch.channels_last)
            self.pipeline.vae.to(memory_format=torch.channels_last)
        except Exception as e:
            logger_p.warning(f"Error in optimization: {str(e)}")

        # The transformer always passes a segment attention mask (flash-attn and
        # SageAttention reject it) and its processor does not consume fused QKV.
        logger_p.info("Skipping QKV fusion and flash attention for Ideogram 4.6")
