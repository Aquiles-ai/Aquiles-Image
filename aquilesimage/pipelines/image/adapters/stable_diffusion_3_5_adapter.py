import inspect
from typing import Any, Dict, Optional
from aquilesimage.hyperkernels.adapter import DiffusersBatchAdapter
from aquilesimage.hyperkernels.request import HyperKernelsRequest

class StableDiffusion3Adapter(DiffusersBatchAdapter):
    """Adapter for diffusers' standard StableDiffusion3Pipeline loop."""

    name = "stable-diffusion-3"
    supported_classes = frozenset({"StableDiffusion3Pipeline"})
    denoiser_attrs = ("transformer",)

    _UNSUPPORTED_REQUEST_KEYS = frozenset(
        {
            "image",
            "images",
            "loras",
            "controlnet",
            "use_lightning",
            "model",
            "callback",
            "callback_on_step_end",
            "callback_on_step_end_tensor_inputs",
            "ip_adapter_image",
            "ip_adapter_image_embeds",
            "prompt_embeds",
            "negative_prompt_embeds",
            "pooled_prompt_embeds",
            "negative_pooled_prompt_embeds",
            "latents",
            "generator",
            "return_dict",
            "device",
            "timeout",
            "use_glm",
            "image_embeds",
            "model_path",
        }
    )

    def request_ineligibility_reason(
        self, pipeline: Any, request: HyperKernelsRequest
    ) -> Optional[str]:
        if not isinstance(request.prompt, str):
            return "only single-string prompts are supported"
        if request.n < 1:
            return "n must be greater than 0"
        if request.height <= 0 or request.width <= 0:
            return "height and width must be positive"
        if request.num_inference_steps <= 0:
            return "num_inference_steps must be positive"
        kwargs = request.generate_kwargs
        for key in self._UNSUPPORTED_REQUEST_KEYS:
            if key in kwargs and kwargs[key] is not None:
                return f"request option {key!r} is not supported by HyperKernels batching"
        output_type = kwargs.get("output_type")
        if output_type not in (None, "pil"):
            return f"output_type={output_type!r} is not supported; only 'pil' is eligible"
        joint_kwargs = kwargs.get("joint_attention_kwargs")
        if joint_kwargs is not None:
            if not isinstance(joint_kwargs, dict):
                return "joint_attention_kwargs must be a dict"
            for key in ("ip_adapter_image_embeds", "ip_adapter_image"):
                if joint_kwargs.get(key) is not None:
                    return "IP-Adapter joint_attention_kwargs are not supported"
        try:
            parameters = set(inspect.signature(type(pipeline).__call__).parameters)
        except (TypeError, ValueError):
            parameters = set()
        for key in kwargs:
            if parameters and key not in parameters:
                return f"request option {key!r} is not accepted by the pipeline"
        return None

    def build_call_kwargs(
        self, pipeline: Any, request: HyperKernelsRequest
    ) -> Dict[str, Any]:
        kwargs = dict(request.generate_kwargs)
        kwargs["prompt"] = request.prompt
        kwargs["height"] = int(request.height)
        kwargs["width"] = int(request.width)
        kwargs["num_inference_steps"] = int(request.num_inference_steps)
        kwargs["num_images_per_prompt"] = int(request.n)
        kwargs["generator"] = self.make_generators(pipeline, request)
        kwargs["output_type"] = "pil"
        kwargs["return_dict"] = True
        kwargs["callback_on_step_end"] = self.make_step_callback(pipeline, request)
        kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
        return kwargs