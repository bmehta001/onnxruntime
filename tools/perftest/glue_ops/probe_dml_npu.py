# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Use the DirectML NPU-only filter; never silently accept GPU or CPU placement."""

import numpy as np
from benchmark_paths import MODELS

import onnxruntime as rt

print(rt.__version__, rt.get_available_providers(), flush=True)
print([(d.ep_name, d.device.vendor, d.device.type) for d in rt.get_ep_devices()], flush=True)
opts = rt.SessionOptions()
opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
opts.enable_mem_pattern = False
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
for name in ("relu-control-1", "matmul-control-10"):
    try:
        session = rt.InferenceSession(
            str(MODELS / f"{name}.onnx"),
            opts,
            providers=[
                ("DmlExecutionProvider", {"device_filter": "npu", "performance_preference": "high_performance"}),
            ],
        )
        session.disable_fallback()
        if session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError(f"Unexpected provider: {session.get_providers()}")
        values = np.ones((1, 32, 32), dtype=np.float16 if name.endswith("-10") else np.float32)
        actual = session.run(None, {"x": values})[0]
        np.testing.assert_array_equal(actual, values * (8 if name.startswith("matmul") else 1))
        print(name, session.get_provider_options(), "passed; verify selected hardware before reporting", flush=True)
    except Exception as exc:
        print(name, type(exc).__name__, exc, flush=True)
