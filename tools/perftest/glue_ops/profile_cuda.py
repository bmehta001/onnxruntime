# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Capture CUDA kernel and memory-transfer activity separately from unprofiled latency."""

import argparse
import os
import subprocess

from benchmark_paths import CUDA, CUDNN, MODELS, NSYS, ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large-int32", action="store_true", help="Profile just the large int32 host latency outlier.")
    args = parser.parse_args()
    os.environ["PATH"] = os.pathsep.join([str(CUDA / "bin" / "x64"), str(CUDNN / "bin"), os.environ["PATH"]])
    folder = ROOT / "cuda-nsys"
    folder.mkdir(exist_ok=True)
    cases = [
        ("cuda-baseline", "cumsum-1-1x8192x1-e0r0"),
        ("cuda-candidate", "cumsum-1-1x8192x1-e0r0"),
        *[("cuda-baseline", f"{op}-1-4x64x64x64") for op in ("where", "pad", "cast", "instancenorm", "batchnorm")],
    ]
    if args.large_int32:
        cases = [(target, "cumsum-6-1024x257x1-e0r0") for target in ("cuda-baseline", "cuda-candidate")]
    for target, model in cases:
        base = folder / f"{target}-{model}"
        binary = ROOT / target / "onnxruntime_perf_test.exe"
        command = [
            str(NSYS),
            "profile",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            "-o",
            str(base),
            str(binary),
            "-e",
            "cuda",
            "-I",
            "-S",
            "4003",
            "-x",
            "1",
            "-y",
            "1",
            "-Z",
            "-D",
            "-m",
            "times",
            "-r",
            "15",
            "-C",
            "session.disable_cpu_ep_fallback|1",
            str(MODELS / f"{model}.onnx"),
            str(base.with_suffix(".csv")),
        ]
        with base.with_suffix(".log").open("wb") as log:
            try:
                code = subprocess.run(
                    command, cwd=binary.parent, stdout=log, stderr=subprocess.STDOUT, timeout=60, check=False
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        print(target, model, code, flush=True)
        if code:
            break
        with base.with_suffix(".stats.log").open("wb") as log:
            subprocess.run(
                [
                    str(NSYS),
                    "stats",
                    "--report",
                    "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum",
                    str(base.with_suffix(".nsys-rep")),
                ],
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=60,
                check=False,
            )
