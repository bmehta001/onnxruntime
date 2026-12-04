# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Compare two source-built onnxruntime_perf_test binaries on a model corpus."""

import argparse
import json
import math
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "webgpu": "WebGpuExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
}
NO_FALLBACK = "session.disable_cpu_ep_fallback"


def session_config(text):
    key, sep, value = text.partition("=")
    if not sep or not key or not value or re.search(r"[\s|]", text) or key == NO_FALLBACK:
        raise argparse.ArgumentTypeError(f"expected SESSION_KEY=VALUE (use --allow-cpu-fallback for {NO_FALLBACK})")
    return key, value


def read_samples(path, count):
    samples = []
    with path.open(encoding="utf-8-sig") as file:
        for i, line in enumerate(file):
            _, seconds, _, _, index = line.rstrip().rsplit(",", 4)
            sample = float(seconds) * 1e6
            if int(index) != i or not math.isfinite(sample) or sample < 0:
                raise ValueError(f"{path.name}: invalid timing row {i}")
            samples.append(sample)
    if len(samples) != count:
        raise ValueError(f"{path.name}: expected {count} timing rows, found {len(samples)}")
    return samples


def profile_providers(run_dir, expected, allow_fallback):
    (trace,) = run_dir.glob("placement_*.json")
    events = json.loads(trace.read_text(encoding="utf-8"))
    counts = Counter(
        event["args"]["provider"]
        for event in events
        if event.get("cat") == "Node" and event.get("args", {}).get("provider")
    )
    if expected not in counts or (not allow_fallback and set(counts) != {expected}):
        raise ValueError(f"expected execution on {expected}; observed {dict(counts)}")
    return dict(counts)


def run_one(binary, model, options, io, run_dir, args, *, profile=False):
    run_dir.mkdir()
    raw = run_dir / "timings.csv"
    count = 3 if profile else args.warmup + args.samples
    flags = [*options, "-r", str(count)]
    if io == "cuda-bound":
        flags.append("-g")
    if profile:
        flags.extend(["-p", str(run_dir / "placement")])
    log = run_dir / "run.log"
    with log.open("wb") as stream:
        subprocess.run(
            [str(binary), *flags, str(model), str(raw)],
            cwd=binary.parent,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            check=True,
        )
    if profile:
        return profile_providers(run_dir, PROVIDERS[args.provider], args.allow_cpu_fallback)
    samples = sorted(read_samples(raw, count)[args.warmup :])
    text = log.read_text(encoding="utf-8", errors="replace")
    creation = re.search(r"Session creation time cost: ([\d.e+-]+) s", text)
    first = re.search(r"First inference time cost: ([\d.e+-]+) ms", text)
    return {
        "create_s": float(creation[1]) if creation else None,
        "first_ms": float(first[1]) if first else None,
        "median_us": statistics.median(samples),
        "p10_us": samples[len(samples) // 10],
        "p90_us": samples[len(samples) * 9 // 10],
    }


def compare(model, case_dir, io, args, options):
    binaries = {"baseline": args.baseline, "candidate": args.candidate}
    result = {"model": str(model), "io": io, "timings": [], "provider_events": {}}
    case_dir.mkdir(parents=True)
    for r in range(args.rounds):
        order = tuple(binaries) if r % 2 == 0 else tuple(reversed(binaries))
        for label in order:
            row = {"variant": label, "round": r}
            result["timings"].append(row)
            run_dir = case_dir / f"{r:02d}-{label}"
            try:
                row.update(run_one(binaries[label], model, options[label], io, run_dir, args))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                row["error"] = str(error)
    for label, binary in binaries.items():
        try:
            result["provider_events"][label] = run_one(
                binary, model, options[label], io, case_dir / f"profile-{label}", args, profile=True
            )
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result["provider_events"][label] = {"error": str(error)}
    if any("error" in row for row in [*result["timings"], *result["provider_events"].values()]):
        return result
    for label in binaries:
        medians = [row["median_us"] for row in result["timings"] if row["variant"] == label]
        result[label] = {"median_us": statistics.median(medians), "range_us": [min(medians), max(medians)]}
    if result["candidate"]["median_us"] > 0:
        result["speedup"] = result["baseline"]["median_us"] / result["candidate"]["median_us"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Path to the baseline onnxruntime_perf_test")
    parser.add_argument("--candidate", type=Path, required=True, help="Path to the candidate onnxruntime_perf_test")
    parser.add_argument("--output", type=Path, required=True, help="New directory for summaries, raw timing and traces")
    parser.add_argument("--provider", choices=PROVIDERS, default="cuda")
    parser.add_argument("--ep-options", help="Common perftest -i option string in key|value format")
    parser.add_argument("--baseline-config", type=session_config, action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--candidate-config", type=session_config, action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="Accept mixed placement, not CPU-only runs")
    parser.add_argument("--io", choices=("host", "cuda-bound", "both"), default="host")
    parser.add_argument("--threads", type=int, default=1, help="Fixed intra-op thread count; inter-op is always one")
    parser.add_argument("--opt-level", type=int, choices=(0, 1, 2, 3, 99), default=99)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=10, help="Discard this many samples after perftest's first run")
    parser.add_argument("--samples", type=int, default=51)
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per child process")
    parser.add_argument("--generated-inputs", action="store_true", help="Use seeded synthetic tensor inputs")
    parser.add_argument("--dim", action="append", default=[], help="Free dimension override, NAME:SIZE")
    parser.add_argument("--model-list", type=Path, help="One ONNX path per line, relative to the list location")
    parser.add_argument("models", nargs="*", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.rounds, args.samples, args.timeout) < 1 or args.warmup < 0:
        parser.error("threads, rounds, samples, and timeout must be positive; warmup must be nonnegative")
    if args.io != "host" and args.provider != "cuda":
        parser.error("cuda-bound I/O requires --provider cuda")
    args.baseline, args.candidate = args.baseline.resolve(), args.candidate.resolve()
    if not args.baseline.is_file() or not args.candidate.is_file():
        parser.error("both perf test binaries must exist")
    models = list(args.models)
    if args.model_list:
        for line in args.model_list.read_text(encoding="utf-8-sig").splitlines():
            path = line.strip()
            if path and not path.startswith("#"):
                models.append(args.model_list.parent / path)
    models = list(dict.fromkeys(model.resolve() for model in models))
    if not models:
        parser.error("provide at least one ONNX model via --model-list or positional paths")
    for model in models:
        if model.suffix.lower() != ".onnx" or not model.is_file():
            parser.error(f"not an ONNX file: {model}")
        if not args.generated_inputs and sum(path.is_dir() for path in model.parent.glob("test_data_set_*")) != 1:
            parser.error(f"{model}: expected one test_data_set_* directory for repeatable input")

    flags = ["-e", args.provider, "-x", str(args.threads), "-y", "1", "-o", str(args.opt_level), "-D", "-m", "times"]
    if args.generated_inputs:
        flags.extend(["-I", "-S", "4003"])
    for dim in args.dim:
        flags.extend(["-f", dim])
    if args.ep_options:
        flags.extend(["-i", args.ep_options])
    variant_options = {}
    for label in ("baseline", "candidate"):
        config = dict(getattr(args, f"{label}_config"))
        if args.provider != "cpu" and not args.allow_cpu_fallback:
            config[NO_FALLBACK] = "1"
        variant_options[label] = (
            [*flags, "-C", " ".join(f"{key}|{value}" for key, value in config.items())] if config else flags
        )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(
        json.dumps({"arguments": vars(args), "models": models, "options": variant_options}, default=str, indent=2)
        + "\n",
        encoding="utf-8",
    )
    ios = ("host", "cuda-bound") if args.io == "both" else (args.io,)
    failures = 0
    with (output / "results.jsonl").open("w", encoding="utf-8") as file:
        for index, model in enumerate(models, start=1):
            for io in ios:
                case_dir = output / f"case-{index:04d}" / io
                result = compare(model, case_dir, io, args, variant_options)
                file.write(json.dumps(result) + "\n")
                file.flush()
                name = f"case-{index:04d} {model.name} {io}"
                if "speedup" in result:
                    print(f"{name}: {result['speedup']:.3f}x", flush=True)
                else:
                    failures += 1
                    print(f"{name}: incomplete comparison, see {case_dir} and results.jsonl", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
