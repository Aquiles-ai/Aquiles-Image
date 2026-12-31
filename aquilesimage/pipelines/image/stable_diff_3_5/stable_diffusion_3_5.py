import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import StableDiffusion3Pipeline
from aquilesimage.utils import setup_colored_logger
import os
import logging
from aquilesimage.models import LoRAConfig
from aquilesimage.runtime import loadLoRA
from aquilesimage.models import BasePipeline

logger_p = setup_colored_logger("Aquiles-Image-Pipelines", logging.DEBUG)

class PipelineSD3(BasePipeline):
    def __init__(self, model_path: str | None = None, dist_inf: bool = False, load_lora: bool = False, conf_lora: LoRAConfig | None = None, cpu_offload: bool = False):
        self.model_path = model_path or os.getenv("MODEL_PATH")
        self.pipeline: StableDiffusion3Pipeline | None = None
        self.device: str | None = None
        self.dist_inf = dist_inf
        self.pipelines = {}
        self.load_lora = load_lora
        self.conf_lora = conf_lora
        self.cpu_offload = cpu_offload
        self.cpu_offload_enabled = False

    def start(self):
        torch.set_float32_matmul_precision("high")

        if hasattr(torch._inductor, 'config'):
            if hasattr(torch._inductor.config, 'conv_1x1_as_mm'):
                torch._inductor.config.conv_1x1_as_mm = True
            if hasattr(torch._inductor.config, 'coordinate_descent_tuning'):
                torch._inductor.config.coordinate_descent_tuning = True
            if hasattr(torch._inductor.config, 'epilogue_fusion'):
                torch._inductor.config.epilogue_fusion = False
            if hasattr(torch._inductor.config, 'coordinate_descent_check_all_directions'):
                torch._inductor.config.coordinate_descent_check_all_directions = True

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.allow_tf32 = True

        if torch.cuda.is_available():
            model_path = self.model_path or "stabilityai/stable-diffusion-3.5-large"
            logger_p.info("Loading CUDA")
            self.device = "cuda"
            self.pipeline = StableDiffusion3Pipeline.from_pretrained(
                model_path,
                dtype=torch.float16,
            )

            if self.cpu_offload:
                if getattr(self.pipeline, "hf_device_map", None):
                    logger_p.warning(
                        "Pipeline was loaded with a device map; resetting it before CPU offloading"
                    )
                    self.pipeline.reset_device_map()
                logger_p.info("Enabling model CPU offloading")
                self.pipeline.enable_model_cpu_offload()
                self.cpu_offload_enabled = True
                logger_p.info("Model CPU offloading enabled")
            else:
                self.pipeline.to(device=self.device)
                self.cpu_offload_enabled = False

            if self.load_lora:
                loadLoRA(self.pipeline, self.conf_lora)

            torch.cuda.empty_cache()

            if hasattr(self.pipeline, 'transformer') and self.pipeline.transformer is not None:
                self.pipeline.transformer = self.pipeline.transformer.to(
                    memory_format=torch.channels_last
                )

            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
                print("xformers enabled")
            except Exception as e:
                print(f"xformers not available: {e}")

            try:
                self.enable_flash_attn()
            except Exception as e:
                print(f"flash_attn not available: {e}")
                pass

        elif torch.backends.mps.is_available():
            if self.cpu_offload:
                logger_p.warning("CPU offloading is only supported on CUDA, ignoring it for MPS")
            model_path = self.model_path or "stabilityai/stable-diffusion-3.5-medium"
            logger_p.info("Loading MPS for Mac M Series")
            self.device = "mps"
            self.pipeline = StableDiffusion3Pipeline.from_pretrained(
                model_path,
            ).to(device=self.device)
        else:
            raise Exception("No CUDA or MPS device available")

    def optimization(self):
        pass

    def hyperkernels_adapter(self):
        from aquilesimage.pipelines.image.adapters import StableDiffusion3Adapter

        return StableDiffusion3Adapter()

