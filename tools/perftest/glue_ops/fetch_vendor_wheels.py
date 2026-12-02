# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Verify publication dates and wheel hashes; install pinned Windows wheels from PyPI offline."""

import datetime
import hashlib
import json
import subprocess
import sys
from urllib.request import urlopen

from benchmark_paths import ROOT

PINS = {
    "onnxruntime-openvino": "1.24.1",
    "openvino": "2025.4.1",
    "numpy": "2.2.6",
    "openvino-telemetry": "2025.2.0",
    "flatbuffers": "25.12.19",
    "protobuf": "6.33.5",
    "packaging": "26.0",
    "sympy": "1.14.0",
    "mpmath": "1.3.0",
}


out = ROOT / "vendor-wheels"
out.mkdir(parents=True, exist_ok=True)
environment = "ov-probe-env"
if "--directml" in sys.argv:
    environment = "dml-probe-env"
    PINS["onnxruntime-directml"] = "1.24.4"
    for package in ("onnxruntime-openvino", "openvino", "openvino-telemetry"):
        PINS.pop(package)
if not (ROOT / environment / "Scripts" / "python.exe").is_file():
    subprocess.run(["uv", "venv", "--python", "3.13", str(ROOT / environment)], check=True)
for package, version in PINS.items():
    with urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=15) as response:
        release = json.load(response)
    wheel = next(
        item
        for item in release["urls"]
        if item["filename"].endswith(
            ("-cp313-cp313-win_amd64.whl", "-cp310-abi3-win_amd64.whl", "-cp39-abi3-win_amd64.whl", "-none-any.whl")
        )
    )
    published = datetime.date.fromisoformat(wheel["upload_time_iso_8601"][:10])
    if published >= datetime.date(2026, 11, 16) or wheel["yanked"]:
        raise RuntimeError(f"Unapproved wheel: {wheel['filename']} published {published}")
    path = out / wheel["filename"]
    expected = wheel["digests"]["sha256"]
    if not path.exists():
        target = subprocess.check_output(["wsl", "-e", "wslpath", "-u", str(path)], text=True).strip()
        subprocess.run(["wsl", "-e", "curl", "-fsSL", "--max-time", "90", wheel["url"], "-o", target], check=True)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise RuntimeError(f"Invalid digest for {path.name}")
    print(published, path.name, flush=True)

subprocess.run(
    [
        "uv",
        "pip",
        "install",
        "--no-index",
        "--find-links",
        str(out),
        "--python",
        str(ROOT / environment / "Scripts" / "python.exe"),
        *[f"{k}=={v}" for k, v in PINS.items()],
    ],
    check=True,
)
