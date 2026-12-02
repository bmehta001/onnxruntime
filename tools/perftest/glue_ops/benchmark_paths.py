# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Configure Windows build inputs and keep generated benchmark results out of source."""

import os
from pathlib import Path


def configured(name, default):
    return Path(os.environ.get(name, default)).resolve()


TOOL_DIR = Path(__file__).resolve().parent
REPO = TOOL_DIR.parents[2]
WORKTREES = REPO.parent if REPO.parent.name == ".worktrees" else REPO / ".worktrees"
ROOT = configured("ORT_GLUE_RESULTS", REPO / "build" / "glue-ops")
SOURCE = configured("ORT_GLUE_CUDA_SOURCE", WORKTREES / "perf-cuda-cumsum-f32-i32")
BASELINE = os.environ.get("ORT_GLUE_CUDA_BASELINE", "e33b295a7b")
CACHE = configured("ORT_GLUE_CUDA_CACHE", WORKTREES / "build-cuda" / "build" / "cuda" / "Release")
WEBGPU_BUILD = configured("ORT_GLUE_WEBGPU_BUILD", WORKTREES / "webgpu-perf" / "build" / "webgpu" / "Release")
CUDA = configured("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
CUDNN = configured("CUDNN_PATH", r"C:\tools\cudnn-9.28-cu13")
NSYS = configured(
    "ORT_GLUE_NSYS", r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe"
)
MODELS = ROOT / "models"
