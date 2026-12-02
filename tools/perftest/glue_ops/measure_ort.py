# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Time ORT sessions in alternating baseline/candidate order; preserve raw timings and errors."""

import argparse
import csv
import json
import os
import re
import statistics
import subprocess

from benchmark_paths import CACHE, CUDA, CUDNN, MODELS, ROOT

THREADS = 1
RUNS = 61
DROP = 10
PERF = "onnxruntime_perf_test.exe"


def run(profile, target, binary, io, model, number, result):
    log = ROOT / "perf-logs"
    log.mkdir(exist_ok=True)
    name = f"{target}-{io}-{model.stem}-{number}"
    out = ROOT / "perf-raw"
    out.mkdir(exist_ok=True)
    raw = out / f"{name}.csv"
    if raw.exists():
        raw.unlink()
    options = [
        "-e",
        profile,
        "-I",
        "-S",
        "4003",
        "-x",
        str(THREADS),
        "-y",
        str(THREADS),
        "-Z",
        "-D",
        "-m",
        "times",
        "-r",
        str(RUNS),
    ]
    if profile != "cpu":
        options.extend(["-C", "session.disable_cpu_ep_fallback|1"])
    if io == "device":
        options.append("-g")
    row = {"target": target, "provider": profile, "host_or_device": io, "model": model.stem, "round": number}
    logfile = log / f"{name}.log"
    try:
        with logfile.open("wb") as stream:
            record = subprocess.run(
                [str(binary), *options, str(model), str(raw)],
                cwd=binary.parent,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=90,
                check=False,
            )
        code = record.returncode
    except subprocess.TimeoutExpired:
        code = "timeout"
    if code or not raw.exists():
        row["status"] = f"failed {code}"
    else:
        rows = list(csv.reader(raw.open(newline="")))
        perf = sorted(float(item[1]) * 1e6 for item in rows[DROP:])
        if not perf:
            row["status"] = "no measurements"
        else:
            text = logfile.read_text(errors="replace").replace("\x00", "")
            compile_time = re.search(r"Session creation time cost: ([\d.e+-]+)", text)
            first = re.search(r"First inference time cost: ([\d.e+-]+)", text)
            row |= {
                "status": "ok",
                "median_us": statistics.median(perf),
                "p10_us": perf[len(perf) // 10],
                "p90_us": perf[len(perf) * 9 // 10],
                "compile_s": compile_time.group(1) if compile_time else None,
                "first_ms": first.group(1) if first else None,
            }
    result.write(json.dumps(row) + "\n")
    result.flush()
    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["cuda-pair", "cuda-other", "cpu"])
    parser.add_argument("--model", help="Limit the run to an exact fixture name from the selected suite.")
    args = parser.parse_args()
    os.environ["PATH"] = os.pathsep.join([str(CUDA / "bin" / "x64"), str(CUDNN / "bin"), os.environ["PATH"]])
    configs = {
        "cuda-pair": [
            ("cuda", label, ROOT / label / PERF, io)
            for io in ("host", "device")
            for label in ("cuda-baseline", "cuda-candidate")
        ],
        "cuda-other": [("cuda", "cuda-baseline", ROOT / "cuda-baseline" / PERF, io) for io in ("host", "device")],
        "cpu": [("cpu", "cpu-baseline", CACHE / "Release" / PERF, "host")],
    }[args.suite]
    cumsum = [
        "cumsum-1-1x32x1-e0r0",
        "cumsum-1-1x257x1-e0r0",
        "cumsum-1-1x8192x1-e0r0",
        "cumsum-1-1x521x3-e1r1",
        "cumsum-6-1024x257x1-e0r0",
        "cumsum-6-4x513x32-e0r0",
    ]
    floats = sorted(
        p.stem for p in MODELS.glob("*-1-*.onnx") if not p.stem.startswith("cumsum") and "-control-" not in p.stem
    )
    keys, rounds = ([cumsum[i] for i in (0, 2, 4, 5)], 3) if args.suite == "cuda-pair" else (floats, 3)
    if args.suite == "cpu":
        keys += [cumsum[1], cumsum[2], cumsum[3], cumsum[4]]
    if args.model:
        if args.model not in keys:
            parser.error(f"{args.model} is not in the {args.suite} suite")
        keys = [args.model]
    with (ROOT / f"{args.suite}-timings.jsonl").open("w") as result:
        for r in range(rounds):
            for key in keys[:: (-1 if r % 2 else 1)]:
                for profile, target, binary, io in configs[:: (-1 if r % 2 else 1)]:
                    run(profile, target, binary, io, MODELS / f"{key}.onnx", r, result)
