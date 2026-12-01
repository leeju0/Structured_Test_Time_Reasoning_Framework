"""
Common configuration module.

- Consolidates model path, GPU usage, CUDA_VISIBLE_DEVICES, etc. 
  from entrypoints (run.py, serve.py) to avoid duplication.
- Default values maintain existing code behavior as much as possible.

Environment variables:
- MODEL_PATH: path to gguf model
- CUDA: GPU id to use (set in CUDA_VISIBLE_DEVICES)
- N_CTX: context length
- N_GPU_LAYERS: llama.cpp's n_gpu_layers (-1 for max GPU usage)
- VERBOSE: "1"/"true" for verbose=True
- SHOW_LOGS: "1"/"true" to show execution logs (default: False)
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(key: str, default: bool = False) -> bool:
    v = os.environ.get(key, None)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass(frozen=True)
class Settings:
    model_path: str
    cuda: str
    n_ctx: int
    n_gpu_layers: int
    verbose: bool
    show_logs: bool  # Control execution log output


def get_settings() -> Settings:
    return Settings(
        model_path=os.environ.get(
            "MODEL_PATH",
            "./models/gemma-3-27b-it-q4_0.gguf",
        ),
        cuda=os.environ.get("CUDA", "1"),
        n_ctx=int(os.environ.get("N_CTX", "7000")),
        n_gpu_layers=int(os.environ.get("N_GPU_LAYERS", "-1")),
        verbose=_env_bool("VERBOSE", default=False),
        show_logs=_env_bool("SHOW_LOGS", default=False),  # Default False (off)
    )


def apply_cuda_visible_devices(settings: Settings) -> None:
    """
    Set CUDA_VISIBLE_DEVICES before llama_cpp captures CUDA.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(settings.cuda)


