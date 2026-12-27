import torch
import logging
from aquilesimage.models import ImageModel, LoRAConfig
from aquilesimage.utils import setup_colored_logger
from aquilesimage.utils.model_identity import normalize_model_name, validate_model_identity_config
from aquilesimage.pipelines.image.stable_diff_3_5 import PipelineSD3
from aquilesimage.pipelines.image.flux import PipelineFlux, PipelineFlux2Klein, PipelineFlux2, PipelineFluxKontext, PipelineFlux2KleinKV
from aquilesimage.pipelines.image.z_image import PipelineZImageTurbo, PipelineZImage
from aquilesimage.pipelines.image.qwen_image import PipelineQwenImage, PipelineQwenImageEdit, PipelineQwenImage21
from aquilesimage.pipelines.image.glm import PipelineGLMImage
from aquilesimage.pipelines.image.auto import AutoPipelineDiffusers, AutoPipelineI2IDiffusers
from aquilesimage.pipelines.image.nucleus import PipelineNucelusImage
from aquilesimage.pipelines.image.ernie import PipelineErnieImage
from aquilesimage.pipelines.image.ideogram import PipelineIdeogram4, PipelineIdeogram46
from aquilesimage.pipelines.image.gguf import PipelineGGUFAuto
from aquilesimage.pipelines.image.krea2 import PipelineKrea2, PipelineKrea2LoRA
from typing import Literal
import json

logger_p = setup_colored_logger("Aquiles-Image-Pipelines", logging.DEBUG)

class ModelPipelineInit:
    def __init__(self, model: str, low_vram: bool = False, auto_pipeline: bool = False, 
                device_map_flux2: str | None = None, dist_inf: bool = False, 
                auto_type: Literal["t2i", "i2i"] | None = None, load_lora: bool = False,
                conf_lora: LoRAConfig | None = None, mode: Literal["eager", "piecewise"] = "eager",
                cpu_offload: bool = False, reference_pipeline: str | None = None):
        _, normalized_reference = validate_model_identity_config(
            model=model,
            model_reference_pipeline=reference_pipeline,
            auto_pipeline=auto_pipeline,
        )
        self.model = normalize_model_name(model) or model
        self.reference_pipeline = normalized_reference
        self.impl_model = normalized_reference or self.model
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "mps"
        self.model_type = None
        self.low_vram = low_vram
        self.auto_pipeline = auto_pipeline
        self.device_map_flux2 = device_map_flux2
        self.dist_inf = dist_inf
        self.auto_type = auto_type
        self.load_lora = load_lora
        self.conf_lora = conf_lora
        self.mode = mode
        self.cpu_offload = cpu_offload

        self.models = ImageModel

        self.stablediff3 = [
            self.models.SD3_MEDIUM,
            self.models.SD3_5_LARGE,
            self.models.SD3_5_LARGE_TURBO,
            self.models.SD3_5_MEDIUM
        ]

        self.flux = [
            self.models.FLUX_1_DEV,
            self.models.FLUX_1_SCHNELL,
            self.models.FLUX_1_KREA_DEV
        ]

        self.flux_kontext = [
            self.models.FLUX_1_KONTEXT_DEV
        ]

        self.z_image = [
            self.models.Z_IMAGE_TURBO
        ]

        self.z_image_base = [
            self.models.Z_IMAGE_BASE
        ]

        self.qwen_image = [
            self.models.QWEN_IMAGE,
            self.models.QWEN_IMAGE_2512
        ]

        self.qwen_image_edit = [
            self.models.QWEN_IMAGE_EDIT_BASE,
            self.models.QWEN_IMAGE_EDIT_2511,
            self.models.QWEN_IMAGE_EDIT_2509
        ]

        self.qwen_image_2_1 = [
            self.models.QWEN_IMAGE_2_1
        ]

        self.flux2 = [
            self.models.FLUX_2_4BNB,
            self.models.FLUX_2
        ]

        self.flux2_klein = [
            self.models.FLUX_2_KLEIN_4B, 
            self.models.FLUX_2_KLEIN_9B
        ]

        self.flux2_klein_kv = [
            self.models.FLUX_2_KLEIN_9B_KV
        ]

        self.glm_image = [
            self.models.GLM
        ]

        self.nucleus_image = [
            self.models.NUCLEUS_IMAGE
        ]

        self.ernie_image = [
            self.models.ERNIE_IMAGE,
            self.models.ERNIE_IMAGE_TURBO
        ]

        self.ideogram4 = [
            self.models.IDEOGRAM4
        ]

        self.ideogram4_6 = [
            self.models.IDEOGRAM4_6
        ]

        self.krea2 = [
            self.models.KREA2TURBO,
            self.models.KREA2RAW
        ]

        self.krea2lora = [
            self.models.KREA2RETROANIME,
            self.models.KREA2SUNSET,
            self.models.KREA2VINTAGE,
            self.models.KREA2RAINBOW,
            self.models.KREA2DARKB,
            self.models.KREA2DOTMA,
            self.models.KREA2KDS,
            self.models.KREA2SOFT
        ]


    def initialize_pipeline(self):
        if not self.model:
            raise ValueError("Model name not provided")

        impl_model = self.impl_model

        # Base Models
        if impl_model in self.stablediff3:
            self.pipeline = PipelineSD3(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora, cpu_offload=self.cpu_offload)
        elif impl_model in self.flux:
            self.pipeline = PipelineFlux(self.model, self.low_vram, self.load_lora, self.conf_lora, self.mode)
        elif impl_model in self.z_image:
            self.pipeline = PipelineZImageTurbo(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.flux2:
            if impl_model == self.models.FLUX_2_4BNB:
                self.pipeline = PipelineFlux2(
                    self.model, True, self.device_map_flux2, self.dist_inf,
                    load_lora=self.load_lora, conf_lora=self.conf_lora,
                    reference_model=impl_model,
                )
            else:
                self.pipeline = PipelineFlux2(
                    self.model, False, None, self.dist_inf,
                    load_lora=self.load_lora, conf_lora=self.conf_lora,
                    reference_model=impl_model,
                )
        elif impl_model in self.qwen_image:
            self.pipeline = PipelineQwenImage(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.qwen_image_edit:
            self.pipeline = PipelineQwenImageEdit(
                self.model, self.dist_inf, load_lora=self.load_lora,
                conf_lora=self.conf_lora, reference_model=impl_model,
            )
        elif impl_model in self.qwen_image_2_1:
            self.pipeline = PipelineQwenImage21(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.flux_kontext:
            self.pipeline = PipelineFluxKontext(self.model, self.low_vram, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.flux2_klein:
            self.pipeline = PipelineFlux2Klein(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.glm_image:
            self.pipeline = PipelineGLMImage(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.z_image_base:
            self.pipeline = PipelineZImage(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.flux2_klein_kv:
            self.pipeline = PipelineFlux2KleinKV(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.nucleus_image:
            self.pipeline = PipelineNucelusImage(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.ernie_image:
            self.pipeline = PipelineErnieImage(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.ideogram4:
            self.pipeline = PipelineIdeogram4(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.ideogram4_6:
            self.pipeline = PipelineIdeogram46(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif impl_model in self.krea2lora:
            krea_lora_scale = 1.0
            if self.load_lora:
                if self.conf_lora is not None and self.conf_lora.scale is not None:
                    krea_lora_scale = float(self.conf_lora.scale)
                else:
                    logger_p.warning(
                        "Krea2-LoRA models already include their style adapter; "
                        "a custom LoRA on top is not supported and will be ignored."
                    )
            self.pipeline = PipelineKrea2LoRA(self.model, lora_scale=krea_lora_scale)
        elif impl_model in self.krea2:
            self.pipeline = PipelineKrea2(self.model, load_lora=self.load_lora, conf_lora=self.conf_lora)
        elif self.model.startswith("gguf:"):
            from aquilesimage.utils.gguf_utils import verify_registry, AQUILES_GGUF_REGISTRY
 
            model_id = self.model[len("gguf:"):]
 
            logger_p.info(f"GGUF model requested: '{model_id}' - verifying registry...")
            verify_registry()
 
            with open(AQUILES_GGUF_REGISTRY, "r", encoding="utf-8") as f:
                registry = json.load(f)
 
            if model_id not in registry:
                raise ValueError(
                    f"GGUF model '{model_id}' not found in registry. "
                    f"Available: {list(registry.keys())}. "
                    f"Run 'aquiles-image gguf-download --model-id {model_id}' to add it first."
                )
 
            entry = registry[model_id]
            logger_p.info(f"Registry entry resolved for '{model_id}': {entry['gguf_repo']}/{entry['gguf_file']}")
 
            self.pipeline = PipelineGGUFAuto(
                entry=entry,
                low_vram=self.low_vram,
                load_lora=self.load_lora,
                conf_lora=self.conf_lora,
            )
        elif self.auto_pipeline:
            if self.auto_type is not None:
                if self.auto_type == "t2i":
                    logger_p.info(f"Loading model '{self.model}' with 'AutoPipelineDiffusers'")
                    self.pipeline = AutoPipelineDiffusers(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
                elif self.auto_type == "i2i":
                    logger_p.info(f"Loading model '{self.model}' with 'AutoPipelineI2IDiffusers'")
                    self.pipeline = AutoPipelineI2IDiffusers(self.model, self.dist_inf, load_lora=self.load_lora, conf_lora=self.conf_lora)
            else:
                raise ValueError(f"You must specify the AutoPipeline type with '--auto-pipeline-type t2i (Text to Image) or i2i (Image to Image)'")
        else:
            raise ValueError(f"Unsupported model or enable the '--auto-pipeline' option. Model: {self.model}")

        return self.pipeline