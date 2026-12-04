# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Compare opt-in CUDA fusions on synthetic models with host and device-resident I/O."""

import argparse
import ctypes as ct
import json
import os
import statistics
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import onnxruntime as ort

FUSIONS = {
    "skip-rmsnorm": (
        "SkipSimplifiedLayerNormFusion",
        "ep.cuda.enable_skip_rms_norm_fusion",
        ["Add", "SimplifiedLayerNormalization"],
        ["SkipSimplifiedLayerNormalization"],
    ),
    "swiglu": (
        "SwiGluProjectionFusion",
        "ep.cuda.enable_swiglu_projection_fusion",
        ["MatMulNBits", "MatMulNBits", "SwiGLU"],
        ["MatMulNBits", "SwiGLU"],
    ),
}


def build_case(label, m, k, n=0, expose_sum=False):
    rng = np.random.default_rng(108)
    shape = (1, m, k)
    dtype = TensorProto.FLOAT16
    inputs = [helper.make_tensor_value_info("X", dtype, shape)]
    if label == "skip-rmsnorm":
        inputs.append(helper.make_tensor_value_info("R", dtype, shape))
        outputs = [helper.make_tensor_value_info("Y", dtype, shape)]
        if expose_sum:
            outputs.append(helper.make_tensor_value_info("Sum", dtype, shape))
        feed = {name: rng.uniform(-1, 1, shape).astype("float16") for name in ("X", "R")}
        scale = rng.uniform(0.5, 1.5, (k,)).astype("float16")
        nodes = [
            helper.make_node("Add", ["X", "R"], ["Sum"]),
            helper.make_node("SimplifiedLayerNormalization", ["Sum", "W"], ["Y"], epsilon=1e-5),
        ]
        initializers = [numpy_helper.from_array(scale, "W")]
    else:
        outputs = [helper.make_tensor_value_info("Y", dtype, (1, m, n))]
        nodes, initializers = [], []
        for weight in ("G", "U"):
            packed = rng.integers(0, 256, (n, k // 32, 16), dtype=np.uint8)
            scale = rng.uniform(0.0005, 0.002, n * (k // 32)).astype("float16")
            initializers.extend(
                (numpy_helper.from_array(packed, weight + "W"), numpy_helper.from_array(scale, weight + "S"))
            )
            nodes.append(
                helper.make_node(
                    "MatMulNBits",
                    ["X", weight + "W", weight + "S"],
                    [weight],
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    bits=4,
                    block_size=32,
                )
            )
        nodes.append(helper.make_node("SwiGLU", ["G", "U"], ["Y"], domain="com.microsoft", round_activation=1))
        feed = {"X": rng.uniform(-1, 1, shape).astype("float16")}
    graph = helper.make_graph(nodes, label, inputs, outputs, initializer=initializers)
    model = helper.make_model(
        graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    return model.SerializeToString(), feed, [output.name for output in outputs]


def cuda_call(lib, name, *args):
    result = getattr(lib, name)(*args)
    if result:
        raise RuntimeError(f"{name} returned CUDA error {result}")


def cuda_resource(cleanup, lib, resource):
    handle = ct.c_void_p()
    cuda_call(lib, f"cuda{resource}Create", ct.byref(handle))
    cleanup.callback(cuda_call, lib, f"cuda{resource}Destroy", handle)
    return handle


def make_session(label, model, stream, enabled):
    optimizer, opt_in, before, after = FUSIONS[label]
    with tempfile.TemporaryDirectory() as temp_dir:
        optimized = Path(temp_dir) / "optimized.onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        so.optimized_model_filepath = str(optimized)
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        if enabled:
            so.add_session_config_entry(opt_in, "1")
        else:
            so.add_session_config_entry("optimization.disable_specified_optimizers", optimizer)
        session = ort.InferenceSession(
            model, so, providers=[("CUDAExecutionProvider", {"user_compute_stream": str(stream.value)})]
        )
        if session.get_providers()[:1] != ["CUDAExecutionProvider"]:
            raise RuntimeError(f"CUDA provider did not initialize: {session.get_providers()}")
        ops = [n.op_type for n in onnx.load(optimized, load_external_data=False).graph.node]
        if sorted(ops) != sorted(after if enabled else before):
            raise RuntimeError(f"Unexpected optimized graph, enabled={enabled}: {ops}")
        return session


def bind(sessions, feed, outputs, reference):
    inputs = {name: ort.OrtValue.ortvalue_from_numpy(array, "cuda", 0) for name, array in feed.items()}
    buffers = [ort.OrtValue.ortvalue_from_shape_and_type(x.shape, x.dtype, "cuda", 0) for x in reference]
    bindings = []
    for session in sessions:
        binding = session.io_binding()
        for name, value in inputs.items():
            binding.bind_ortvalue_input(name, value)
        for name, buffer in zip(outputs, buffers, strict=True):
            binding.bind_ortvalue_output(name, buffer)
        binding.synchronize_inputs()
        bindings.append(binding)
    return bindings, (inputs, buffers)


def measure(label, case, lib, stream, start, end, rounds):
    model, feed, outputs = build_case(label, **case)
    sessions = [make_session(label, model, stream, enabled) for enabled in (False, True)]
    base, candidate = [session.run(None, feed) for session in sessions]
    for ref, actual in zip(base, candidate, strict=True):
        np.testing.assert_allclose(actual, ref, rtol=2e-3, atol=2e-3)
    bindings, _bound_values = bind(sessions, feed, outputs, base)
    for session, binding in zip(sessions, bindings, strict=True):
        for _ in range(20):
            session.run_with_iobinding(binding)
            session.run(None, feed)

    run_options = ort.RunOptions()
    run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")
    repeat = 60 if case["m"] < 32 else 25
    samples = [{"host_us": [], "device_stream_us": []} for _ in sessions]
    for r in range(rounds):
        for i in (0, 1) if r % 2 == 0 else (1, 0):
            session, binding = sessions[i], bindings[i]
            started = time.perf_counter_ns()
            for _ in range(repeat):
                session.run(None, feed)
            samples[i]["host_us"].append((time.perf_counter_ns() - started) / repeat / 1000)
            cuda_call(lib, "cudaEventRecord", start, stream)
            for _ in range(repeat):
                session.run_with_iobinding(binding, run_options)
            cuda_call(lib, "cudaEventRecord", end, stream)
            cuda_call(lib, "cudaEventSynchronize", end)
            ms = ct.c_float()
            cuda_call(lib, "cudaEventElapsedTime", ct.byref(ms), start, end)
            samples[i]["device_stream_us"].append(ms.value * 1000 / repeat)
    result = {"case": case, "calls_per_sample": repeat}
    for mode, sample in zip(("disabled", "enabled"), samples, strict=True):
        result[mode] = {key: {"median": statistics.median(values), "samples": values} for key, values in sample.items()}
    return result


def kernel_probe(label, mode, lib, stream):
    case = {"m": 32, "k": 4096} if label == "skip-rmsnorm" else {"m": 1, "k": 1024, "n": 3072}
    model, feed, outputs = build_case(label, **case)
    session = make_session(label, model, stream, enabled=mode == "enabled")
    reference = session.run(None, feed)
    (binding,), _bound_values = bind([session], feed, outputs, reference)
    for _ in range(20):
        session.run_with_iobinding(binding)
    cuda_call(lib, "cudaProfilerStart")
    try:
        for _ in range(51):
            session.run_with_iobinding(binding)
        cuda_call(lib, "cudaStreamSynchronize", stream)
    finally:
        cuda_call(lib, "cudaProfilerStop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=FUSIONS)
    parser.add_argument("--rounds", default=9, type=int)
    parser.add_argument("--kernel-probe", choices=("disabled", "enabled"))
    parser.add_argument("--cudart", type=Path, required=True, help="CUDA runtime library matching the ORT build")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    ort.disable_telemetry_events()
    lib = (ct.WinDLL if os.name == "nt" else ct.CDLL)(str(args.cudart.resolve()))
    with ExitStack() as cleanup:
        stream = cuda_resource(cleanup, lib, "Stream")
        if args.kernel_probe:
            kernel_probe(args.label, args.kernel_probe, lib, stream)
            return
        start, end = [cuda_resource(cleanup, lib, "Event") for _ in range(2)]
        cases = (
            [
                {"m": m, "k": k, "expose_sum": expose_sum}
                for m, k in ((1, 1024), (32, 4096), (512, 4096))
                for expose_sum in (False, True)
            ]
            if args.label == "skip-rmsnorm"
            else [{"m": m, "k": k, "n": n} for k, n in ((1024, 3072), (2048, 8192)) for m in (1, 16, 128)]
        )
        for case in cases:
            print(json.dumps(measure(args.label, case, lib, stream, start, end, args.rounds)), flush=True)


if __name__ == "__main__":
    main()
