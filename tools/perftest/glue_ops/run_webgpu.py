# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Run independent, bounded WebGPU timing and profiling processes."""

import argparse
import subprocess
from pathlib import Path

from benchmark_paths import MODELS, ROOT

BINARY = ROOT / "webgpu-local" / "measure_webgpu.exe"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--output", type=Path, help="Results directory for a build variant")
    parser.add_argument("--preserve-device", action="store_true")
    parser.add_argument("mode", choices=["timing", "profile", "scan-profile", "check"])
    parser.add_argument("filters", nargs="+")
    args = parser.parse_args()
    binary = args.binary.resolve()
    folder = args.output.resolve() if args.output else ROOT / "webgpu-results"
    profiles = folder / "profiles" if args.output else ROOT / "webgpu-profiles"
    folder.mkdir(parents=True, exist_ok=True)
    failed = False
    for token in args.filters:
        stem = folder / f"{args.mode}-{token}"
        command = [str(binary), str(MODELS), str(profiles), args.mode, token]
        if args.preserve_device:
            command.append("--preserve-device")
        with stem.with_suffix(".csv").open("wb") as out, stem.with_suffix(".log").open("wb") as err:
            try:
                status = subprocess.run(
                    command,
                    cwd=binary.parent,
                    stdout=out,
                    stderr=err,
                    timeout=args.timeout,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                status = "timeout"
        count = max(0, len(stem.with_suffix(".csv").read_text().splitlines()) - 1)
        print(f"{token}: status={status}, rows={count}", flush=True)
        failed |= status != 0
    raise SystemExit(int(failed))
