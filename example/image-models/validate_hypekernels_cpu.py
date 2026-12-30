"""Run the HypeKernels CPU test suite in Modal from the pushed branch."""

import os
import subprocess
import sys

import modal

BRANCH = "feature-the-continuous-batching-engine-is-being-added"
REPO_URL = "https://github.com/Aquiles-ai/Aquiles-Image.git"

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
    .run_commands(
        f"git clone --depth 1 --branch {BRANCH} --single-branch {REPO_URL} /workspace"
    )
)

app = modal.App("hypekernels-cpu-validation")


@app.function(image=image, timeout=900)
def run_tests() -> int:
    subprocess.run(
        ["git", "-C", "/workspace", "fetch", "--depth", "1", "origin", BRANCH],
        check=True,
    )
    subprocess.run(
        ["git", "-C", "/workspace", "reset", "--hard", "FETCH_HEAD"],
        check=True,
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace"
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test/test_hypekernels.py"],
        cwd="/workspace",
        env=env,
    )
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    code = run_tests.remote()
    if code != 0:
        raise SystemExit(code)
