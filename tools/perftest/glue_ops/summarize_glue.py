# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Summarize available raw timings in compact Markdown tables (all latencies in us)."""

import csv
import json
import sqlite3
import statistics
from collections import defaultdict

from benchmark_paths import ROOT


def json_rows(filename):
    p = ROOT / filename
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def csv_rows(filename):
    p = ROOT / filename
    if not p.exists():
        return []
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def median(rows, key):
    return statistics.median(float(x[key]) for x in rows)


def group(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def times(rows):
    if not rows:
        return "-"
    return f"{median(rows, 'median_us'):.1f} [{median(rows, 'p10_us'):.1f}, {median(rows, 'p90_us'):.1f}]"


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def cuda_trace_rows():
    for path in sorted((ROOT / "cuda-nsys").glob("*.sqlite")):
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            data = defaultdict(list)
            for name, duration in db.execute("""
                SELECT s.value, (k.end - k.start) / 1000.0
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
            """):
                data[name].append(duration)
            for label, size, duration in db.execute("""
                SELECT e.label, m.bytes, (m.end - m.start) / 1000.0
                FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN ENUM_CUDA_MEMCPY_OPER e ON m.copyKind = e.id
            """):
                data[f"{label} {size} B"].append(duration)
            try:
                data["CUDA memset"] = [
                    duration
                    for (duration,) in db.execute("SELECT (end - start) / 1000.0 FROM CUPTI_ACTIVITY_KIND_MEMSET")
                ]
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc):
                    raise
        yield from (
            (
                path.stem,
                name,
                str(len(samples)),
                f"{statistics.median(samples):.2f}",
                f"{min(samples):.2f}-{max(samples):.2f}",
            )
            for name, samples in data.items()
            if samples
        )


def render():
    print("### CUDA kernel-only (CUDA events)\n")
    shapes = {(1, 257, 1), (1, 8192, 1), (4, 513, 32), (1024, 257, 1), (1024, 1024, 1)}
    rows = (
        r
        for r in csv_rows("cuda-device-summary.csv")
        if tuple(int(r[k]) for k in ("outer", "width", "inner")) in shapes
        and r["exclusive"] == "0"
        and r["reverse"] == "0"
    )
    table(
        ("Dtype", "Outer x width x inner", "Baseline", "Candidate", "Speedup"),
        [
            (
                r["dtype"],
                "x".join(r[k] for k in ("outer", "width", "inner")),
                f"{float(r['base_us']):.3f} [{float(r['base_p10']):.3f}, {float(r['base_p90']):.3f}]",
                f"{float(r['b256_us']):.3f} [{float(r['b256_p10']):.3f}, {float(r['b256_p90']):.3f}]",
                f"{float(r['base_us']) / float(r['b256_us']):.2f}x",
            )
            for r in rows
        ],
    )

    print("### CUDA ORT Release pair\n")
    paired = group(
        (r for r in json_rows("cuda-pair-timings.jsonl") if r["status"] == "ok"), ("model", "host_or_device", "target")
    )
    table(
        ("Model", "I/O", "Baseline", "Candidate", "Speedup"),
        [
            (model, io, times(b), times(c), f"{median(b, 'median_us') / median(c, 'median_us'):.2f}x")
            for model, io in sorted({k[:2] for k in paired})
            if (b := paired[model, io, "cuda-baseline"]) and (c := paired[model, io, "cuda-candidate"])
        ],
    )

    print("### CUDA Nsight Systems device activity (separate profiled sessions)\n")
    table(("Model", "Kernel or transfer", "Count", "Median", "Min-max"), cuda_trace_rows())

    print("### CPU and CUDA other ops (characterization only)\n")
    other = group(
        (r for suite in ("cpu", "cuda-other") for r in json_rows(f"{suite}-timings.jsonl") if r["status"] == "ok"),
        ("model", "provider", "host_or_device"),
    )
    table(
        ("Model", "CPU host", "CUDA host", "CUDA device-resident"),
        [
            (
                model,
                times(other[model, "cpu", "host"]),
                times(other[model, "cuda", "host"]),
                times(other[model, "cuda", "device"]),
            )
            for model in sorted({k[0] for k in other})
        ],
    )

    print("### WebGPU host-visible, NHWC vs NCHW\n")
    webgpu_rows = {
        (r["model"], r["layout"], r["round"]): r
        for p in sorted((ROOT / "webgpu-results").glob("timing-*.csv"))
        for r in csv_rows(p)
        if r["status"] == "ok"
    }
    webgpu = group(webgpu_rows.values(), ("model", "layout"))
    table(
        ("Model", "NHWC", "NCHW", "Max abs error vs CPU"),
        [
            (
                model,
                times(webgpu[model, "NHWC"]),
                times(webgpu[model, "NCHW"]),
                f"{max(float(r['max_abs_error']) for layout in ('NHWC', 'NCHW') for r in webgpu[model, layout]):.6g}",
            )
            for model in sorted({k[0] for k in webgpu})
            if not model.startswith("cumsum-") or model.endswith("e0r0")
        ],
    )

    print("### WebGPU device dispatches (calibrated D3D12)\n")
    rows = []
    for path in sorted((ROOT / "webgpu-profiles").glob("*.json")):
        events = json.loads(path.read_text())
        qualified = [e for e in events if e.get("args", {}).get("clock_alignment") == "d3d12_clock_calibration"]
        counts = defaultdict(list)
        for event in qualified:
            counts[event["name"].rsplit("&", 1)[-1]].append(float(event["dur"]))
        if counts:
            rows.append(
                (
                    path.stem.split("_")[0],
                    ", ".join(
                        f"{op}: {statistics.median(samples):.1f} (n={len(samples)})" for op, samples in counts.items()
                    ),
                )
            )
    table(("Model and preferred layout", "Median kernel dispatch"), rows)

    print("### OpenVINO Iris Xe baseline\n")
    native = {r["model"]: r for r in csv_rows("openvino.csv") if r["device"] == "GPU.0"}
    ort = {r["model"]: r for r in json_rows("openvino-ep.jsonl") if r["device"] == "GPU.0"}
    keys = [k for k in native if "-1-" in k and ("4x64x64x64" in k or "1x257x1-e0r0" in k)]
    table(
        ("Model", "ORT create / first", "ORT steady state", "Native steady state", "Native summed node"),
        [
            (
                k,
                f"{ort[k]['compile_us']:.0f} / {ort[k]['first_infer_us']:.0f}" if ort[k]["status"] == "ok" else "-",
                times([ort[k]]) if ort[k]["status"] == "ok" else "Rejected",
                times([native[k]]),
                native[k]["profile_node_us"],
            )
            for k in sorted(keys)
            if k in ort
        ],
    )


if __name__ == "__main__":
    render()
