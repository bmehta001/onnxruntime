# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Verify ORT OpenVINO device assignment, correctness, and host-visible latency."""

import argparse
import json
import statistics
import time

import numpy as np
import openvino as ov
from benchmark_paths import MODELS, ROOT

import onnxruntime as rt

DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1000


def options(prefix=None, strict=True):
    so = rt.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if strict:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if prefix:
        so.enable_profiling = True
        so.profile_file_prefix = str(prefix)
    return so


def provider(device):
    return ("OpenVINOExecutionProvider", {"device_type": device, "num_of_threads": 1})


def benchmark(path, device):
    row = {"device": device, "model": path.stem}
    try:
        so = options()
        start = time.perf_counter_ns()
        session = rt.InferenceSession(str(path), so, providers=[provider(device)])
        row["compile_us"] = elapsed(start)
        session.disable_fallback()
        if session.get_providers()[0] != "OpenVINOExecutionProvider":
            raise RuntimeError(f"ORT changed providers: {session.get_providers()}")
        rng = np.random.default_rng(4003)
        feed = {
            i.name: (
                rng.integers(0, 2, i.shape, dtype=np.int32)
                if i.type in {"tensor(int32)", "tensor(bool)"}
                else rng.normal(0, 0.1, i.shape)
            ).astype(DTYPES[i.type])
            for i in session.get_inputs()
        }
        start = time.perf_counter_ns()
        result = session.run(None, feed)[0]
        row["first_infer_us"] = elapsed(start)
        for _ in range(10):
            session.run(None, feed)
        samples = []
        for _ in range(51):
            start = time.perf_counter_ns()
            session.run(None, feed)
            samples.append(elapsed(start))
        samples.sort()
        row |= {"median_us": statistics.median(samples), "p10_us": samples[5], "p90_us": samples[45]}
        del session
        reference = rt.InferenceSession(str(path), options(strict=False), providers=["CPUExecutionProvider"])
        expected = reference.run(None, feed)[0]
        tolerance = 0.02 if result.dtype == np.float16 else 0.005
        if result.dtype.kind in "biu":
            np.testing.assert_array_equal(result, expected)
        else:
            np.testing.assert_allclose(result, expected, rtol=tolerance, atol=tolerance)
        row["max_abs_error"] = float(np.max(np.abs(result.astype("float64") - expected)))
        folder = ROOT / "vendor-profiles"
        folder.mkdir(exist_ok=True)
        placement = rt.InferenceSession(
            str(path), options(folder / f"{device}-{path.stem}"), providers=[provider(device)]
        )
        placement.disable_fallback()
        placement.run(None, feed)
        with open(placement.end_profiling(), encoding="utf-8") as file:
            record = json.load(file)
        row["providers"] = sorted(
            {e["args"]["provider"] for e in record if e.get("cat") == "Node" and "provider" in e.get("args", {})}
        )
        if row["providers"] != ["OpenVINOExecutionProvider"]:
            raise RuntimeError(f"Unexpected node placements: {row['providers']}")
        row["status"] = "ok"
    except Exception as exc:
        row |= {"status": "failed", "error": str(exc)}
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", nargs="+")
    args = parser.parse_args()
    core = ov.Core()
    print(rt.__version__, ov.__version__, rt.get_available_providers(), core.available_devices, flush=True)
    with (ROOT / "openvino-ep.jsonl").open("w") as file:
        models = sorted(MODELS.glob("*.onnx"))
        for index, path in enumerate(models):
            name = path.stem
            if name.startswith("cumsum-") and "x257x1-e0r0" not in name and "x521x3-e1r1" not in name:
                continue
            for device in args.devices[:: (-1 if index % 2 else 1)]:
                row = benchmark(path, device)
                file.write(json.dumps(row) + "\n")
                file.flush()
                print(device, name, row["status"], flush=True)
