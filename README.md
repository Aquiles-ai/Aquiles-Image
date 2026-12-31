<div align="center">

# Aquiles-Image

<img src="https://res.cloudinary.com/dmtomxyvm/image/upload/v1763763684/aquiles_image_m6ej7u.png" alt="Aquiles-Image Logo" width="800"/>

### **Self-hosted image/video generation with OpenAI-compatible APIs**

*🚀 FastAPI • Diffusers • Drop-in replacement for OpenAI*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Latest-green.svg)](https://fastapi.tiangolo.com)
[![OpenAI Compatible](https://img.shields.io/badge/OpenAI-Compatible-orange.svg)](https://platform.openai.com/docs/api-reference/images)
[![PyPI Version](https://img.shields.io/pypi/v/aquiles-image.svg)](https://pypi.org/project/aquiles-image/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/aquiles-image?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=MAGENTA&left_text=downloads)](https://pypi.org/project/aquiles-image/)
[![Docs](https://img.shields.io/badge/Docs-Read%20the%20Docs-brightgreen.svg)](https://aquiles-ai.github.io/aquiles-image-docs/) 
[![View Code Wiki](https://www.gstatic.com/_/boq-sdlc-agents-ui/_/r/YUi5dj2UWvE.svg)](https://codewiki.google/github.com/aquiles-ai/aquiles-image)
[![Docker Pulls](https://img.shields.io/endpoint?url=https://statsapi-umber.vercel.app/docker/stats/aquiles-image&style=flat-square&logo=docker)](https://hub.docker.com/u/f4k3r22)

</div>

## 🎯 What is Aquiles-Image?

**Aquiles-Image** is a production-ready API server that lets you run state-of-the-art image and video generation models on your own infrastructure. OpenAI-compatible by design, switch from external APIs to self-hosted in under 5 minutes with zero code changes.

> External image APIs are expensive, slow, and send your data to third parties. Aquiles-Image runs on your hardware, costs nothing per request, and works with the OpenAI client you already use.

### Why Aquiles-Image?

| Challenge | Aquiles-Image Solution |
|-----------|------------------------|
| 💸 **Expensive external APIs** | Run models locally with unlimited usage |
| 🔒 **Data privacy concerns** | Your images never leave your server |
| 🐌 **Slow inference** | Advanced optimizations for 3x faster generation |
| 🔧 **Complex setup** | One command to run any supported model |
| 🚫 **Vendor lock-in** | OpenAI-compatible, switch without rewriting code |

### Key Features

- **🔌 OpenAI Compatible** - Use the official OpenAI client with zero code changes
- **⚡ Intelligent Batching** - Automatic request grouping by shared parameters for maximum throughput on single or multi-GPU setups
- **🎨 30+ Optimized Models** - Image (FLUX, SD3.5, Qwen, Z-Image, GLM, Krea, Ideogram...) + video (Wan2.x, HunyuanVideo, LTX, MiniMax...) + unlimited via AutoPipeline (Only T2I)
- **🚀 Multi-GPU Support** - Distributed inference with dynamic load balancing across GPUs (image models) for horizontal scaling
- **🛠️ Superior DevX** - Simple CLI, dev mode for testing, built-in monitoring
- **🎬 Advanced Video** - Text-to-video with Wan2.x and HunyuanVideo series (+ Turbo variants)
- **🧩 LoRA Support** - Load any LoRA from HuggingFace or a local path via a simple JSON config file, compatible with all native models and AutoPipeline
- **⚙️ GGUF Support** - Run quantized GGUF transformers (Q2_K, Q4_K, Q8_0…) via a curated registry — lower VRAM, same OpenAI-compatible API
- **📈 Built-in Benchmarking** - Measure throughput and latency percentiles of your deployment with configurable load profiles

## 🚀 Quick Start

### Installation

```bash
# From PyPI (recommended)
pip install aquiles-image

# From source
git clone https://github.com/Aquiles-ai/Aquiles-Image.git
cd Aquiles-Image
pip install .
```

### Launch Server

**Single-Device Mode (Default)**
```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium"
```

**Multi-GPU Distributed Mode (Image Models Only)**
```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium" --dist-inference
```

> **Distributed Inference Note**: Enable multi-GPU mode by adding the `--dist-inference` flag. Each GPU will load a copy of the model, so ensure each GPU has sufficient VRAM. The system automatically balances load across GPUs and groups requests with shared parameters for maximum throughput.

### Generate Your First Image

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:5500", api_key="not-needed")

result = client.images.generate(
    model="stabilityai/stable-diffusion-3.5-medium",
    prompt="a white siamese cat",
    size="1024x1024"
)

print(f"Image URL: {result.data[0].url}")
```

That's it! You're now generating images with the same API you'd use for OpenAI.

Image URLs are built from the request `Host` header, so they work with whatever address the client used to reach the server. If the server sits behind a proxy or a public domain, set the public base explicitly:

```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium" --public-url https://images.example.com
```

### Image Storage & Cleanup

Generated images are written to the system temp directory (`/tmp/images` on Linux) by default. Use `--image-dir`, the `image_dir` config key, or the `AQUILES_IMAGE_DIR` environment variable to store them on a persistent volume:

```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium" --image-dir /var/lib/aquiles/images
```

Remove old files with the `clean-images` command. It only matches generated `img*` files with `.png`, `.jpg`, `.jpeg`, or `.webp` extensions, so unrelated files in the directory are left untouched:

```bash
# Delete generated images older than 60 minutes (default)
aquiles-image clean-images --image-dir /var/lib/aquiles/images

# Preview the selection without deleting anything
aquiles-image clean-images --image-dir /var/lib/aquiles/images --dry-run

# Delete every generated image
aquiles-image clean-images --image-dir /var/lib/aquiles/images --all
```

The command is designed to run from an external cron, keeping cleanup logic out of the API process:

```cron
# Run every hour
0 * * * * aquiles-image clean-images --image-dir /var/lib/aquiles/images >> /var/log/aquiles-clean-images.log 2>&1
```

## 🎨 Supported Models

### Text-to-Image (`/images/generations`)

- `stabilityai/stable-diffusion-3-medium`
- `stabilityai/stable-diffusion-3.5-medium` 
- `stabilityai/stable-diffusion-3.5-large`
- `stabilityai/stable-diffusion-3.5-large-turbo`
- `black-forest-labs/FLUX.1-dev`
- `black-forest-labs/FLUX.1-schnell`
- `black-forest-labs/FLUX.1-Krea-dev`
- `black-forest-labs/FLUX.2-dev` * 
- `diffusers/FLUX.2-dev-bnb-4bit`
- `Tongyi-MAI/Z-Image-Turbo`
- `Qwen/Qwen-Image`
- `Qwen/Qwen-Image-2512`
- `Qwen/Qwen-Image-2.1`
- `black-forest-labs/FLUX.2-klein-4B`
- `black-forest-labs/FLUX.2-klein-9B`
- `zai-org/GLM-Image` - (This model is usually the slowest to execute in relative terms)
- `Tongyi-MAI/Z-Image`
- `black-forest-labs/FLUX.2-klein-9b-kv`
- `NucleusAI/Nucleus-Image`
- `baidu/ERNIE-Image`
- `baidu/ERNIE-Image-Turbo`
- `ideogram-ai/ideogram-4-nf4-diffusers`
- `ideogram-ai/Ideogram-4.6-dev`
- `krea/Krea-2-Turbo`
- `krea/Krea-2-LoRA-retroanime`
- `krea/Krea-2-LoRA-sunsetblur`
- `krea/Krea-2-LoRA-vintagetarot`
- `krea/Krea-2-LoRA-rainywindow`
- `krea/Krea-2-LoRA-darkbrush`
- `krea/Krea-2-LoRA-dotmatrix`
- `krea/Krea-2-LoRA-kidsdrawing`
- `krea/Krea-2-LoRA-softwatercolor`
- `krea/Krea-2-Raw`

### Image-to-Image (`/images/edits`)

- `black-forest-labs/FLUX.1-Kontext-dev`
- `diffusers/FLUX.2-dev-bnb-4bit` - Supports multi-image editing. Maximum 10 input images.
- `black-forest-labs/FLUX.2-dev` * - Supports multi-image editing. Maximum 10 input images.
- `Qwen/Qwen-Image-Edit` 
- `Qwen/Qwen-Image-Edit-2509` - Supports multi-image editing. Maximum 3 input images.
- `Qwen/Qwen-Image-Edit-2511` - Supports multi-image editing. Maximum 3 input images.
- `Qwen/Qwen-Image-2.1` - Supports multi-image editing. Maximum 10 input images.
- `black-forest-labs/FLUX.2-klein-4B` - Supports multi-image editing. Maximum 10 input images.
- `black-forest-labs/FLUX.2-klein-9B` - Supports multi-image editing. Maximum 10 input images.
- `black-forest-labs/FLUX.2-klein-9b-kv` - Supports multi-image editing. Maximum 10 input images.
- `zai-org/GLM-Image` - Supports multi-image editing. Maximum 5 input images. (This model is usually the slowest to execute in relative terms)
- `ideogram-ai/Ideogram-4.6-dev` - Supports multi-image editing. Maximum 10 input images.

> **\* Note on FLUX.2-dev**: Requires NVIDIA H200.

> **Note on Ideogram 4.6**: Gated model; accept the license on Hugging Face and set `HF_TOKEN`. Requires `diffusers` from main and `transformers>=5.18.0`. Runs 12 steps without classifier-free guidance by default. Install `opencv-python-headless` to enable snapback on same-size edits.

### Text-to-Video and Image-to-Video (Only LTX-2/LTX-2.3/LTX-2.5 accept T2V and I2V, other models only accept T2V) (`/videos`)

#### Wan2.2 Series
- `Wan-AI/Wan2.2-T2V-A14B` (High quality, 40 steps - start with `--model "wan2.2"`)
- `Aquiles-ai/Wan2.2-Turbo` ⚡ **9.5x faster** - Same quality in 4 steps! (start with `--model "wan2.2-turbo"`)

#### Wan2.1 Series
- `Wan-AI/Wan2.1-T2V-14B` (High quality, 40 steps - start with `--model "wan2.1"`)
- `Aquiles-ai/Wan2.1-Turbo` ⚡ **9.5x faster** - Same quality in 4 steps! (start with `--model "wan2.1-turbo"`)
- `Wan-AI/Wan2.1-T2V-1.3B` (Lightweight version, 40 steps - start with `--model "wan2.1-3B"`)
- `Aquiles-ai/Wan2.1-Turbo-fp8` ⚡ **9.5x faster + FP8 optimized** - 4 steps (start with `--model "wan2.1-turbo-fp8"`)

#### HunyuanVideo-1.5 Series

**Standard Resolution (480p)**
- `Aquiles-ai/HunyuanVideo-1.5-480p` (50 steps - start with `--model "hunyuanVideo-1.5-480p"`)
- `Aquiles-ai/HunyuanVideo-1.5-480p-fp8` (50 steps, FP8 optimized - start with `--model "hunyuanVideo-1.5-480p-fp8"`)
- `Aquiles-ai/HunyuanVideo-1.5-480p-Turbo` ⚡ **12.5x faster** - 4 steps! (start with `--model "hunyuanVideo-1.5-480p-turbo"`)
- `Aquiles-ai/HunyuanVideo-1.5-480p-Turbo-fp8` ⚡ **12.5x faster + FP8 optimized** - 4 steps (start with `--model "hunyuanVideo-1.5-480p-turbo-fp8"`)

**High Resolution (720p)**
- `Aquiles-ai/HunyuanVideo-1.5-720p` (50 steps - start with `--model "hunyuanVideo-1.5-720p"`)
- `Aquiles-ai/HunyuanVideo-1.5-720p-fp8` (50 steps, FP8 optimized - start with `--model "hunyuanVideo-1.5-720p-fp8"`)

#### LTX-2/LTX-2.3/LTX-2.5 (Joint Audio-Visual Generation)

- `Lightricks/LTX-2` (two-stage: 30 + 3 refine steps, up to 1536x1024 - start with `--model "ltx-2"`)
- `Lightricks/LTX-2.3` (single-stage: 30 steps, 768x512 - start with `--model "ltx-2.3"`)
- `Lightricks/LTX-2.5` (distilled two-stage: 8 + 3 steps, up to 1536x1024 - start with `--model "ltx-2.5"`)

#### MiniMax-H3 (Joint Video-Audio Generation)

- `MiniMaxAI/MiniMax-H3` (text-to-video + first-frame image-to-video with joint soundtrack, 24fps 5-15s - start with `--model "minimax-h3"`)

**Image-to-Video example:**

```bash
curl -X POST "https://YOUR_BASE_URL_DEPLOY/videos" \
  -H "Authorization: Bearer dummy-api-key" \
  -H "Content-Type: multipart/form-data" \
  -F prompt="She turns around and smiles, then slowly walks out of the frame." \
  -F model="ltx-2" \
  -F size="1280x720" \
  -F seconds="8" \
  -F input_reference="@sample_720p.jpeg;type=image/jpeg"
```

> **VRAM Requirements**: Most models need 24GB+ VRAM. All video models require H100/A100-80GB. FP8 optimized versions offer better memory efficiency.

[**📖 Full models documentation**](https://aquiles-ai.github.io/aquiles-image-docs/#models) and more models in [**🎬 Aquiles-Studio**](https://huggingface.co/collections/Aquiles-ai/aquiles-studio)

### 🔍 Can't find the model you're looking for?

If the model you need isn't in our native list, you can still run virtually **any architecture** based on Diffusers (SD 1.5, SDXL, etc.) using our **AutoPipeline** implementation. 

Check out the [**🧪 Advanced Features**](#-advanced-features) section to learn how to deploy any Hugging Face model with a single command.

## 💡 Examples

### Generating Images

https://github.com/user-attachments/assets/00e18988-0472-4171-8716-dc81b53dcafa

https://github.com/user-attachments/assets/00d4235c-e49c-435e-a71a-72c36040a8d7

### Editing Images

<div align="center">

| Input + Prompt | Result |
|----------------|--------|
| <img src="https://res.cloudinary.com/dmtomxyvm/image/upload/v1764807968/Captura_de_pantalla_1991_as3v28.png" alt="Edit Script" width="500"/> | <img src="https://res.cloudinary.com/dmtomxyvm/image/upload/v1764807952/Captura_de_pantalla_1994_ffmko2.png" alt="Edit Result" width="500"/> |

</div>

### Generating Videos

https://github.com/user-attachments/assets/7b1270c3-b77b-48df-a0fe-ac39b2320143

> **Note**: Video generation with `wan2.2` takes ~30 minutes on H100. With `wan2.2-turbo`, it takes only ~3 minutes! Only one video can be generated at a time.

**Video and audio generation**



https://github.com/user-attachments/assets/b7104dc3-5306-4e6a-97e5-93a6c1e73f54



**Beyond the output examples shown above, you can check the [Example](https://github.com/Aquiles-ai/Aquiles-Image/tree/main/example) folder where you'll find examples of how to deploy Aquiles-Image with [Modal](https://modal.com/).**

## 🐳 Docker Deployment

Aquiles-Image ships with ready-to-use Dockerfiles for GPU-backed self-hosted deployment
(CUDA 13.0), one for image models and one for video models. Prebuilt images are published
to Docker Hub, or you can build them yourself from source. Both Dockerfiles live in the
[`docker/`](https://github.com/Aquiles-ai/Aquiles-Image/tree/main/docker) folder, along
with a dedicated [README](https://github.com/Aquiles-ai/Aquiles-Image/tree/main/docker)
covering build arguments, volumes, and environment variables in detail.

### Pull (recommended)

Prebuilt images are published on Docker Hub:

- Image models: [`f4k3r22/aquiles-image`](https://hub.docker.com/r/f4k3r22/aquiles-image)
- Video models: [`f4k3r22/aquiles-video`](https://hub.docker.com/r/f4k3r22/aquiles-video)

```bash
docker pull f4k3r22/aquiles-image:latest   # image models
docker pull f4k3r22/aquiles-video:latest   # video models
```

### Build from source

```bash
# Image model, PyPI packages, default Python
docker build -f docker/Dockerfile.image -t aquiles-image .

# Video model, from source, extra deps
docker build -f docker/Dockerfile.video \
  --build-arg FROM_SOURCE=true \
  --build-arg EXTRA_DEPS="wandb" \
  -t aquiles-video .
```

### Run

```bash
docker run -p 8000:5500 \
  --gpus all \
  -v hf_cache_vol:/root/.cache/huggingface \
  -v aquiles_data_vol:/root/.local/share \
  -e HF_TOKEN=hf_xxxxx \
  f4k3r22/aquiles-image:latest aquiles-image serve --host "0.0.0.0"
```

> **Note**: `HF_TOKEN` is optional and only needed for gated Hugging Face models. Volumes
> keep the model cache and app data across container restarts. Replace the image name
> with `f4k3r22/aquiles-video:latest` (or your locally built `aquiles-image`/`aquiles-video`
> tag) depending on which workload you're running.

See the [Docker README](https://github.com/Aquiles-ai/Aquiles-Image/tree/main/docker) for
the full list of build arguments (`PYTHON_VERSION`, `FROM_SOURCE`, `EXTRA_DEPS`,
`TORCH_VERSION`), volume layout, and runtime configuration.

## 🧪 Advanced Features

### AutoPipeline - Run Any Diffusers Model

Run any model compatible with `AutoPipelineForText2Image` or `AutoPipelineForImage2Image` from HuggingFace:

```bash
aquiles-image serve \
  --model "stabilityai/stable-diffusion-xl-base-1.0" \
  --auto-pipeline \
  --set-steps 30 \
  --auto-pipeline-type t2i # or i2i for Image to Image
```

**Supported models include:**
- `stable-diffusion-v1-5/stable-diffusion-v1-5`
- `stabilityai/stable-diffusion-xl-base-1.0`
- Any HuggingFace model compatible with `AutoPipelineForText2Image` or `AutoPipelineForImage2Image`

**Trade-offs:**
- ⚠️ Slower inference than native implementations
- ⚠️ Experimental - may have stability issues

### Reference Pipeline - Run Merged Fine-Tunes with Native Implementations

Load a **merged fine-tune** (a full checkpoint with the fine-tune weights already merged, not an unmerged LoRA/PEFT adapter) using the optimized pipeline implementation of a natively supported image model. Model weights are loaded from `--model`, while the pipeline implementation, optimizations, and API behavior are selected by `--model-reference-pipeline`:

```bash
aquiles-image serve \
  --model "org/my-flux-merged-finetune" \
  --model-reference-pipeline "black-forest-labs/FLUX.1-dev"
```

- `--model` must be a complete merged fine-tune or architecture-compatible checkpoint (full pipeline components compatible with the reference). To apply a LoRA adapter on top of a base model instead, use `--load-lora` / `--lora-config`.
- The reference must be a natively supported image model (video models, GGUF models, and Krea2-LoRA style entries are not accepted).
- A natively supported `--model` does not need this flag; using a different reference with a native model is rejected.
- Cannot be combined with `--auto-pipeline`. Works in single-device and distributed mode.
- The effective model behaves like its reference through the API (edit support, defaults, `/model/type`), while `/v1/configs` and `/health` still report the loaded model id.

### Served Model Names - Expose Public Model Aliases

Publish one or more friendly model names through the OpenAI-compatible API while keeping the real model id internal. Repeat the flag or separate names with commas:

```bash
aquiles-image serve \
  --model "org/my-flux-finetune" \
  --model-reference-pipeline "black-forest-labs/FLUX.1-dev" \
  --served-model-name "flux-finetune" \
  --served-model-name "my-image-model"
```

- `/v1/models` lists only the configured aliases; without `--served-model-name` it lists the canonical model id.
- Requests may use any alias or the canonical loaded model id. Unserved model names return an OpenAI `404` error with `code: "model_not_found"`.
- Both options persist in the CLI configuration and are included in `GET /v1/configs` and `/health`.

### LoRA Support

Load any LoRA from HuggingFace or a local path by passing a JSON config file at startup. Compatible with all native image models and AutoPipeline.

**1. Create a LoRA config file:**

Manually:
```json
{
  "repo_id": "brushpenbob/Flux-retro-Disney-v2",
  "weight_name": "Flux_retro_Disney_v2.safetensors",
  "adapter_name": "flux-retro-disney-v2",
  "scale": 1.0
}
```

Or programmatically using the Python helper:
```python
from aquilesimage.utils import save_lora_config
from aquilesimage.models import LoRAConfig

save_lora_config(
    LoRAConfig(
        repo_id="brushpenbob/Flux-retro-Disney-v2",
        weight_name="Flux_retro_Disney_v2.safetensors",
        adapter_name="flux-retro-disney-v2"
    ),
    "./lora_config.json"
)
```

**2. Start the server with LoRA enabled:**
```bash
aquiles-image serve \
  --model "black-forest-labs/FLUX.1-dev" \
  --load-lora \
  --lora-config "./lora_config.json"
```

Works in both single-device and distributed mode:
```bash
aquiles-image serve \
  --model "black-forest-labs/FLUX.1-dev" \
  --load-lora \
  --lora-config "./lora_config.json" \
  --dist-inference
```

### GGUF Support
 
Run quantized GGUF transformers natively via diffusers — lower VRAM, same API. Only the transformer is quantized; the text encoder, VAE, and tokenizer are still downloaded from the base HuggingFace repo.
 
> ⚠️ `torch.compile` and `enable_sequential_cpu_offload` are not compatible with GGUF. CPU offload is applied automatically.
 
**How it works:** Aquiles-Image maintains a curated registry of tested GGUF checkpoints at [`Aquiles-ai/aquiles-gguf-registry`](https://huggingface.co/datasets/Aquiles-ai/aquiles-gguf-registry) on HuggingFace. The registry maps a short model ID to the GGUF source repo, the base diffusers repo, and the exact classes needed to load it. It does **not** host model weights — it points to third-party repos (city96, QuantStack, etc.) that have already been tested end-to-end. The registry is updated incrementally as new models and quant levels are validated.
 
**1. Download a GGUF model from the registry:**
 
```bash
aquiles-image gguf-download --model-id flux1-dev-q4k
```
 
This will fetch the local registry first (downloading it from HuggingFace if it doesn't exist yet), then download the `.gguf` checkpoint to the HuggingFace cache.
 
**2. Start the server:**
 
```bash
aquiles-image serve --model "gguf:flux1-dev-q4k"
```
 
The `gguf:` prefix tells Aquiles-Image to resolve the model from the registry instead of the standard model list.
 
**3. Update the registry** to pick up newly added models:
 
```bash
aquiles-image gguf-update
```
 
**Generate images** — the API is identical:
 
```python
from openai import OpenAI
 
client = OpenAI(base_url="http://127.0.0.1:5500", api_key="not-needed")
 
result = client.images.generate(
    model="gguf:flux1-dev-q4k",
    prompt="a white siamese cat",
    size="1024x1024"
)
```
 
**Currently supported architectures:** FLUX.1, SD3.5 — more being added progressively. See the full list in [`registry.json`](https://huggingface.co/datasets/Aquiles-ai/aquiles-gguf-registry/blob/main/registry.json). Want to add a model? See [Contributing GGUF entries](CONTRIBUTING.md#adding-gguf-models-to-the-registry) — no code required.

### CPU Offloading - Run SD3/SD3.5 on Low VRAM

Run `StableDiffusion3Pipeline` models on GPUs with limited VRAM by keeping the model components on CPU and moving each one to GPU only when it needs to be executed. This fixes CUDA out-of-memory errors on 16 GB GPUs at the cost of slightly slower inference:

```bash
aquiles-image serve \
  --model "stabilityai/stable-diffusion-3.5-medium" \
  --cpu-offload
```

You can also explicitly disable CPU offloading (e.g. after having it enabled in the config):

```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium" --no-cpu-offload
```

**What it does:**
- Calls `pipeline.enable_model_cpu_offload()` instead of moving the whole pipeline to CUDA
- Reduces VRAM usage significantly for SD3/SD3.5 models
- Works in single-device and distributed mode

Check whether it actually engaged with `GET /v1/configs`: `cpu_offload` shows the requested value and `cpu_offload_active` shows the value applied at runtime. If `cpu_offload=true` but `cpu_offload_active=false`, the offload branch did not run.

> ⚠️ Only compatible with SD3/SD3.5 models (`stabilityai/stable-diffusion-3-medium`, `stabilityai/stable-diffusion-3.5-medium`, `stabilityai/stable-diffusion-3.5-large`, `stabilityai/stable-diffusion-3.5-large-turbo`). Other pipelines ignore this option.
>
> ⚠️ For `stable-diffusion-3.5-large` on GPUs with 16 GB of VRAM, model offloading may not be enough since the full transformer is moved to GPU during execution. Use the `-medium` variant for that VRAM range.

### HyperKernels - Opt-In Continuous Batching (SD3/SD3.5 Text-to-Image)

HyperKernels is an optional continuous batching engine for single-device text-to-image serving. It dynamically coalesces concurrent requests at the denoiser and text encoder forward level instead of only grouping requests with identical parameters up front. It is **disabled by default**: the legacy `BatchPipeline` remains the default path and the automatic fallback.

```bash
aquiles-image serve \
  --model "stabilityai/stable-diffusion-3.5-medium" \
  --hyperkernels
```

**How it works:**
- Eligible requests are routed directly from `BatchPipeline.submit()` to HyperKernels; they skip legacy batch grouping. Ineligible requests (e.g. `output_type` other than `pil`, img2img, callbacks, multi-prompt lists, prompt embeddings or latents) fall back to the legacy batch path.
- Each request keeps its own scheduler and generator while modules and weights are shared. Concurrent requests can fuse compatible in-phase denoiser forwards (CFG rows) and, optionally, text encoder forwards within the fusion windows; otherwise they run solo.
- Prompt embeddings are cached with a bounded LRU cache (per-entry and total byte limits) when `embedding_cache_size > 0`. On CUDA, VAE decoding can overlap on a side stream.
- If a fused forward runs out of memory, HyperKernels retries the calls solo and backs off fused execution briefly instead of failing the requests.

**Tuning options (defaults shown):**

| Flag | Default | Description |
| --- | --- | --- |
| `--hyperkernels` / `--no-hyperkernels` | off | Enable HyperKernels for supported pipelines |
| `--hyperkernels-max-num-seqs` | `4` | Maximum concurrent requests admitted |
| `--hyperkernels-max-num-images` | `16` | Maximum images in flight |
| `--hyperkernels-max-num-pixels` | `8388608` | Maximum requested pixels in flight |
| `--hyperkernels-delay-ms` | `10.0` | Initial admission wait to collect concurrent requests |
| `--hyperkernels-fusion-window-ms` | `5.0` | Denoiser forward fusion window |
| `--hyperkernels-text-fusion-window-ms` | `2.0` | Text encoder forward fusion window |
| `--hyperkernels-coalesce-text-encoder` / `--no-hyperkernels-coalesce-text-encoder` | on | Fuse concurrent text encoder forwards |
| `--hyperkernels-embedding-cache-size` | `16` | Prompt embedding cache entries (`0` disables) |
| `--hyperkernels-vae-decode-overlap` / `--no-hyperkernels-vae-decode-overlap` | on | Overlap CUDA VAE decode on a side stream |

**Requirements and limitations:**
- Initial scope is single-device SD3/SD3.5 text-to-image (`StableDiffusion3Pipeline` via `PipelineSD3`). Distributed inference, CPU offloading, launch-time LoRA, compiled/quantized/PEFT modules and accelerate offload hooks are not supported: those configurations log a warning and keep using the legacy path.
- HyperKernels does not require `torch.compile`; diffusers optimizations (attention backend, `channels_last`, VAE slicing/tiling, schedulers) are preserved.
- Both paths are serialized on the GPU through a shared execution gate, so legacy and HyperKernels requests never run on the device at the same time.
- Runtime counters are exposed under `hyperkernels` in `GET /stats` (fusion stats, embedding cache hits/misses, OOM backoffs, latency).

**Validation (SD3.5 Medium, 1x L40S, fp16, 512x512, 40 steps, guidance 4.0):**

Peak VRAM measured with PyTorch's allocator in the same process (GB):

| Phase | Peak allocated | Peak reserved |
| --- | ---: | ---: |
| Model loaded (idle) | 17.07 | 17.33 |
| Legacy single image | 17.93 | 18.35 |
| Legacy `n=2` batch (2 images) | 18.29 | 18.92 |
| HyperKernels single (cold cache) | 17.99 | 18.41 |
| HyperKernels fused pair (2 concurrent requests) | 18.00 | 18.47 |

- Engine startup adds no significant VRAM (~9 MB allocated over the loaded model).
- The fused pair peaks **~0.28 GB below** the legacy `n=2` batch (4 CFG rows in both cases), so coalescing does not add memory overhead; versus a single legacy request, the expected cost of a 2-image batch is ~0.07 GB.
- Live allocated memory after the fused pair returns to idle is ~17.16 GB (+~78 MB over the loaded model), including the bounded embedding cache (5.46 MB for this prompt) and runtime state.

> ⚠️ HyperKernels is experimental and opt-in. The existing `BatchPipeline` behavior remains unchanged when the flag is off.

### Dev Mode - Test Without Loading Models

Perfect for development, testing, and CI/CD:

```bash
aquiles-image serve --no-load-model
```

**What it does:**
- `--no-load-model` starts the server instantly without GPU and persists `load_model=false`
- Returns test images that simulate real responses
- All endpoints functional with realistic formats
- Same API structure as production

Dev mode is explicit so it cannot be mistaken for a model load failure:

- `/health` returns `{"status": "dev", "dev_mode": true, "model_loaded": false}`
- Every response includes the `X-Aquiles-Dev-Mode: true` header
- The startup log prints a warning and the effective configuration

To return to normal mode, run:

```bash
aquiles-image serve --load-model
```

### Concurrency Control

`--max-concurrent-infer` sets how many image generations can run at the same time (default: 4). By default, requests above that limit are rejected with HTTP 429. Use `--block-request` to make them wait for a free slot instead; if no slot becomes available within 10 minutes, the request returns HTTP 503.

```bash
aquiles-image serve \
  --model "stabilityai/stable-diffusion-3.5-medium" \
  --max-concurrent-infer 2 \
  --block-request
```

### API Key Protection & Playground

#### Securing Your Server with an API Key

You can protect your server by requiring an API key on every request. Simply pass `--api-key` when starting the server:

```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium" --api-key "your-api-key"
```

All requests must then include the key in the `Authorization` header:

```bash
curl -X POST "http://localhost:5500/images/generations" \
  -H "Authorization: Bearer your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "stabilityai/stable-diffusion-3.5-medium", "prompt": "a white siamese cat"}'
```

#### Built-in Playground

Aquiles-Image ships with a built-in interactive playground for testing image models and monitoring server stats — protected by login to prevent unauthorized access. Enable it with `--username` and `--password`:

```bash
aquiles-image serve --model "stabilityai/stable-diffusion-3.5-medium" \
  --api-key "your-api-key" \
  --username "root" \
  --password "root"
```

Once running, open `http://localhost:5500` in your browser. The playground lets you:
- **Generate images** interactively using any loaded image model
- **Visualize server stats** in real time

> **Note**: The playground is only available for image models.

<div align="center">

**Login**

<img src="https://res.cloudinary.com/dmtomxyvm/image/upload/v1790194283/Captura_desde_2026-09-23_14-07-30_hlmc0w.png" width="700"/>

**Playground**

<img src="https://res.cloudinary.com/dmtomxyvm/image/upload/v1790194283/Captura_desde_2026-09-23_14-08-16_ynicpg.png" width="700"/>

</div>

## 📊 Monitoring & Stats

### `/health` - Server Health Check

A public endpoint (no API key required) designed for orchestrators like Kubernetes, Docker, Modal, etc.

- Returns `200 OK` when the server is ready (`status: ok`) or running in dev mode (`status: dev`)
- Returns `503 Service Unavailable` when the model is not available (`status: error`)

```bash
curl http://localhost:5500/health
```

```json
{
  "status": "ok",
  "model": "black-forest-labs/FLUX.1-dev",
  "pipeline": "image",
  "mode": "single-device",
  "dev_mode": false,
  "model_loaded": true,
  "timestamp": 1745623410,
  "devices": [
    {
      "id": "cuda:0",
      "name": "NVIDIA H100 80GB",
      "vram_total_gb": 79.2,
      "vram_free_gb": 51.4
    }
  ]
}
```

### `/stats` - Real-Time Inference Metrics

Aquiles-Image provides a custom `/stats` endpoint for real-time monitoring:

```python
import requests

# Get server statistics
stats = requests.get("http://localhost:5500/stats", 
                    headers={"Authorization": "Bearer YOUR_API_KEY"}).json()

print(f"Total requests: {stats['total_requests']}")
print(f"Total images generated: {stats['total_images']}")
print(f"Queued: {stats['queued']}")
print(f"Completed: {stats['completed']}")
```

### Response Formats

The response varies depending on the model type and configuration:

#### Image Models - Single-Device Mode

```json
{
  "mode": "single-device",
  "total_requests": 150,
  "total_batches": 42,
  "total_images": 180,
  "queued": 3,
  "completed": 147,
  "failed": 0,
  "processing": true,
  "available": false
}
```

#### Image Models - Distributed Mode (Multi-GPU)

```json
{
  "mode": "distributed",
  "devices": {
    "cuda:0": {
      "id": "cuda:0",
      "available": true,
      "processing": false,
      "can_accept_batch": true,
      "batch_size": 4,
      "max_batch_size": 8,
      "images_processing": 0,
      "images_completed": 45,
      "total_batches_processed": 12,
      "avg_batch_time": 2.5,
      "estimated_load": 0.3,
      "error_count": 0,
      "last_error": null
    },
    "cuda:1": {
      "id": "cuda:1",
      "available": true,
      "processing": true,
      "can_accept_batch": false,
      "batch_size": 2,
      "max_batch_size": 8,
      "images_processing": 2,
      "images_completed": 38,
      "total_batches_processed": 10,
      "avg_batch_time": 2.8,
      "estimated_load": 0.7,
      "error_count": 0,
      "last_error": null
    }
  },
  "global": {
    "total_requests": 150,
    "total_batches": 42,
    "total_images": 180,
    "queued": 3,
    "active_batches": 1,
    "completed": 147,
    "failed": 0,
    "processing": true
  }
}
```

#### Video Models

```json
{
  "total_tasks": 25,
  "queued": 2,
  "processing": 1,
  "completed": 20,
  "failed": 2,
  "available": false,
  "max_concurrent": 1
}
```

**Key Metrics:**
- `total_requests/tasks` - Total number of generation requests received
- `total_images` - Total images generated (image models only)
- `queued` - Requests waiting to be processed
- `processing` - Currently processing requests
- `completed` - Successfully completed requests
- `failed` - Failed requests
- `available` - Whether server can accept new requests
- `mode` - Operation mode for image models: `single-device` or `distributed`

### `/configs` - Server Configuration Snapshot

Returns the effective runtime configuration of the running server (requires API key). Useful to keep benchmark reports reproducible. It includes load/runtime diagnostics such as `dev_mode`, `model_loaded`, `cpu_offload`, `cpu_offload_active` and `public_url`:

```bash
curl http://localhost:5500/v1/configs -H "Authorization: Bearer YOUR_API_KEY"
```

```json
{
  "model_name": "stabilityai/stable-diffusion-3.5-medium",
  "load_model": true,
  "dev_mode": false,
  "model_loaded": true,
  "pipeline": "image",
  "auto_pipeline": null,
  "auto_type": null,
  "device_map_flux2": null,
  "dist_inference": false,
  "max_concurrent_infer": 4,
  "block_request": false,
  "steps": 30,
  "guidance_scale": null,
  "seed": null,
  "load_lora": false,
  "max_batch_size": 4,
  "batch_timeout": 0.5,
  "worker_sleep": 0.05,
  "mode": "eager",
  "cpu_offload": false,
  "cpu_offload_active": false,
  "inductor_cache_dir": null,
  "ai_compiler_cache_key": null,
  "public_url": null,
  "versions": {
    "aquiles_image": "0.8.5",
    "torch": "2.9.0+cu130",
    "cuda": "13.0",
    "diffusers": "0.42.1"
  }
}
```

## 📈 Benchmarking

Aquiles-Image ships with a built-in benchmarking tool that measures the real performance of your deployment. It works as a load generator against any running server, simulates production traffic patterns, and reports latency percentiles plus aggregate throughput.

### Installation

The benchmark client requires `httpx`:

```bash
pip install "aquiles-image[bench]"
```

### Generating a Bench Config

Benchmarks are driven by a JSON config file. Generate one programmatically with `save_config()`:

```python
from aquilesimage.bench import BenchConfig, MixedProfile

config = BenchConfig(
    base_url="http://127.0.0.1:5500",
    api_key="dummy-api-key",
    num_prompts=100,
    request_rate=5.0,
    profile=MixedProfile(
        sizes={
            "1024x1024": 0.6,
            "1536x1024": 0.25,
            "512x512": 0.15,
        },
        n=(1, 4),
    ),
    warmup=3,
    seed=42,
    label="production-mixed",
)

config.save_config("bench_production.json")
```

See [`example/aquiles_bench_config.py`](example/aquiles_bench_config.py) for more recipes, including an experiment comparing continuous vs partial batch formation.

### Running the Benchmark

With your server already running:

```bash
aquiles-image bench serve --config-bench bench_production.json
```

Override single fields without editing the file:

```bash
aquiles-image bench serve --config-bench bench_production.json --label eager-run
```

### Load Profiles

| Field | Behavior |
|-------|----------|
| `request_rate=None` | All requests fire at once (burst/saturation mode) |
| `request_rate=5.0` | Requests arrive following a Poisson process at 5 req/s |
| `max_concurrency` | Caps in-flight requests, like a production gateway would |
| `UniformProfile` | Every request uses the same size, batches stay homogeneous |
| `MixedProfile` | Sizes and image counts vary per request, imitating production traffic |

Requests rejected by admission control (`max_concurrent_infer`) are counted separately as HTTP 429 instead of being retried, so the report reflects what real users would experience.

### Results

Each run prints a summary and saves a self-contained JSON report including:

- Throughput in req/s and images/s
- End-to-end latency percentiles (p50/p95/p99)
- A snapshot of the server configuration and GPU info taken from `/v1/configs` and `/health`
- Per-request records when `save_detailed=True`

Reports land in `./bench_results/` by default, ready to compare across runs.

## 🎯 Use Cases

| Who | What |
|-----|------|
| 🚀 **AI Startups** | Build image generation features without API costs |
| 👨‍💻 **Developers** | Prototype with multiple models using one interface |
| 🔬 **Researchers** | Experiment with cutting-edge models easily |


## 📋 Prerequisites

- Python 3.8+
- CUDA-compatible GPU with 24GB+ VRAM (most models)
- 10GB+ free disk space


## 📚 Documentation

- [**Full Documentation**](https://aquiles-ai.github.io/aquiles-image-docs/)
- [**Client Reference**](https://aquiles-ai.github.io/aquiles-image-docs/#client-api)
- [**Model Guide**](https://aquiles-ai.github.io/aquiles-image-docs/#models)

## 🤝 Contributing

We welcome contributions! Whether you want to:
- 🐛 Report bugs and issues
- 🎨 Add support for new image models
- 📝 Improve documentation

Please read our [**Contributing Guide**](CONTRIBUTING.md) to get started.

<div align="center">

**[⭐ Star this project](https://github.com/Aquiles-ai/Aquiles-Image)** • **[🐛 Report issues](https://github.com/Aquiles-ai/Aquiles-Image/issues)** • **[🤝 Contribute](CONTRIBUTING.md)**

*Built with ❤️ for the AI community, as part of the [Aquiles-ai](https://aquiles-ai.vercel.app) open source ecosystem.*

</div>
