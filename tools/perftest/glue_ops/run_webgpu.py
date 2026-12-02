# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Run independent, bounded WebGPU timing and profiling processes."""

import argparse
import subprocess

from benchmark_paths import MODELS, ROOT

BINARY = ROOT / "webgpu-local" / "measure_webgpu.exe"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("mode", choices=["timing", "profile"])
    parser.add_argument("filters", nargs="+")
    args = parser.parse_args()
    folder = ROOT / "webgpu-results"
    folder.mkdir(exist_ok=True)
    for token in args.filters:
        stem = folder / f"{args.mode}-{token}"
        with stem.with_suffix(".csv").open("wb") as out, stem.with_suffix(".log").open("wb") as err:
            try:
                status = subprocess.run(
                    [str(BINARY), str(MODELS), str(ROOT / "webgpu-profiles"), args.mode, token],
                    cwd=BINARY.parent,
                    stdout=out,
                    stderr=err,
                    timeout=args.timeout,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
        count = len(stem.with_suffix(".csv").read_text().splitlines()) - 1
        print(f"{token}: status={status}, timing rows={count}", flush=True)
