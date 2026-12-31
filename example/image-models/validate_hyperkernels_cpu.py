"""Run the HyperKernels CPU suite in Modal against the PyPI release."""

import os
import subprocess
import sys
from pathlib import Path

import modal

AQUILES_VERSION = "0.9.6"
TEST_FILE = Path(__file__).resolve().parents[2] / "test" / "test_hyperkernels.py"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.7.0",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .uv_pip_install(
        "transformers==5.14.1",
        "git+https://github.com/huggingface/diffusers.git",
        f"aquiles-image=={AQUILES_VERSION}",
        "pytest",
        "pydantic>=2",
        "fastapi",
        "pillow",
        "requests",
        "python-multipart",
        "httpx",
        "platformdirs",
        "aiofiles",
        "rich",
    )
    .add_local_file(str(TEST_FILE), "/opt/test_hyperkernels.py")
)

app = modal.App("hyperkernels-cpu-validation")


@app.function(image=image, timeout=900)
def run_tests() -> int:
    env = dict(os.environ)
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "/opt/test_hyperkernels.py"],
        env=env,
    )
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    code = run_tests.remote()
    if code != 0:
        raise SystemExit(code)
