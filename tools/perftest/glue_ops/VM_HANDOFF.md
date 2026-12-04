# Glue-op performance: GPU VM handoff

Use the benchmark branch as the tool checkout, not as the candidate runtime.
The optimizer and kernel changes are on independent branches. The comparisons
below isolate each change; don't merge all the branches and call that an A/B
test. The [Windows laptop evidence](results/laptop/README.md) is a starting point,
not a performance forecast for the VM.

| Comparison | Baseline | Candidate ref on `bmehta001/onnxruntime` |
| --- | --- | --- |
| CPU Where, CumSum, Pad, Cast, InstanceNorm, BatchNorm | `8b2903f2bb` | `bhamehta/perf-cpu-glue-ops` at `1148d6f8fa` |
| CUDA float32/int32 CumSum | `e33b295a7b` | `bhamehta/perf-cuda-cumsum-f32-i32` at `54bc9c36c1` |
| WebGPU CumSum | `8b2903f2bb` quadratic, `1148d6f8fa` first scan | `bhamehta/perf-webgpu-cumsum-chunks` at `c9e9f1ee8a` |
| CUDA FP16 residual RMS normalization | Feature off on the same binary | `bhamehta/perf-cuda-skip-rmsnorm-fusion` at `3b11909928` |
| CUDA FP16 SwiGLU projection packing | Feature off on the same binary | `bhamehta/perf-cuda-swiglu-projection-packing` at `c1029b8fb9` |

`1148d6f8fa` is the published version of the original CPU/WebGPU handoff.
There is no new ORT patch for OpenVINO GPU/NPU. The Windows telemetry fixture
change is unrelated and is not needed for this work.

## Start with a matched CUDA pair

On the VM, verify `nvidia-smi` sees the passed-through GPU. Record its model,
compute capability, driver, toolkit, cuDNN, compiler, host OS, and thread/power
settings. Use matching Release configurations, toolchains, EP settings,
dependencies and architecture flags for both revisions. Build from source.
Use stable packages; exclude Nightly/dev/prerelease CI builds published
2026-11-16 through 2026-11-23. Do not use a GPU run that selected a software
adapter or fell back entirely to CPU.

Linux example (set `CUDA_HOME`, `CUDNN_HOME`, and `SM` for the VM, e.g.
`SM=89` for the measured RTX 4050):

```bash
git clone -b bhamehta/glue-ops-benchmarks https://github.com/bmehta001/onnxruntime.git ort-glue
cd ort-glue
git fetch origin bhamehta/perf-cuda-cumsum-f32-i32
git worktree add --detach ../ort-cumsum-before e33b295a7b
git worktree add --detach ../ort-cumsum-after 54bc9c36c1
tools="$PWD/tools/perftest/glue_ops"
for tree in ../ort-cumsum-before ../ort-cumsum-after; do
  (cd "$tree" && ./build.sh --config Release --build_dir "$PWD/build/vm-cuda" \
    --use_cuda --cuda_home "$CUDA_HOME" --cudnn_home "$CUDNN_HOME" \
    --cmake_extra_defines "CMAKE_CUDA_ARCHITECTURES=$SM" --parallel --skip_tests) || exit 1
done
before="$(realpath ../ort-cumsum-before/build/vm-cuda/Release)"
after="$(realpath ../ort-cumsum-after/build/vm-cuda/Release)"
filter='--gtest_filter=CumSumTest.*:WhereOpTest.*:PadOpTest.*:CastOpTest.*:InstanceNormalizationOpTest.*:BatchNorm*.*'
(cd "$before" && ./onnxruntime_provider_test "$filter")
(cd "$after" && ./onnxruntime_provider_test "$filter")
```

On Windows, use an x64 Visual Studio Developer PowerShell, the same clone
and worktree commands (with `..\ort-cumsum-before` and `..\ort-cumsum-after`),
and run from each worktree:

```powershell
.\build.bat --config Release --build_dir .\build\vm-cuda --use_cuda `
  --cuda_home "$env:CUDA_HOME" --cudnn_home "$env:CUDNN_HOME" `
  --cmake_extra_defines "CMAKE_CUDA_ARCHITECTURES=$sm" --parallel --skip_tests
```

The Visual Studio output is normally `build\vm-cuda\Release\Release`. Make
the CUDA and cuDNN runtime libraries visible on `PATH` (Windows) or through
the dynamic loader (Linux), keeping the per-build ORT libraries beside their
own executable. Check nonzero gtest counts, not just the exit code.

## Run more models

For comparable latency, record one representative `test_data_set_*` per
model/shape case using the
[perftest fixture format](../../../onnxruntime/test/perftest/README.md).
Keep external ONNX weights beside the model at its expected relative paths.
Put one path to an `.onnx` file per line in `models.txt`, relative to that
list (or pass paths as positional arguments). Use separate fixture
directories for prompt/decode, short/long sequence, and different batch
sizes. For correctness, include expected output tensors and run
`onnx_test_runner -e cuda` on the same corpus for both builds, or compare
against trusted application outputs. Check its actual counts and tolerances.
Each input tensor name must match the corresponding model input.
Latency is not a correctness check. Use models and inputs you are authorized
to benchmark; don't add proprietary fixtures, tensors, or raw logs to Git.

```bash
python "$tools/compare_models.py" \
  --baseline "$before/onnxruntime_perf_test" \
  --candidate "$after/onnxruntime_perf_test" \
  --provider cuda --io both --model-list /path/to/models.txt \
  --rounds 6 --warmup 10 --samples 51 --output "$PWD/build/vm-results/cuda"
```

The same Python tool works in PowerShell with the `.exe` paths and
Windows-style input and output paths. For a first smoke run without a
corpus, set `ORT_GLUE_RESULTS` to an output directory, run `make_models.py`,
and pass `--generated-inputs` plus its `models/cumsum-1-1x8192x1-e0r0.onnx`.
Seeded generated tensors are useful for static numeric graphs; use recorded
input values for data-dependent shapes, token IDs, masks, and indices.
For a generated dynamic case, pass `--dim NAME:SIZE` for each symbolic
dimension; otherwise perftest substitutes 1 for unresolved dimensions.

Record the two build SHAs and device information with every results directory.
The runner writes `run.json`, `results.jsonl`, individual logs, raw timings,
and separate placement traces to a **new** output directory. It alternates
baseline/candidate order by round, uses fixed intra/inter-op thread counts,
and reports the median and range of per-process medians. A missing run,
partial CSV, or failed placement check makes the comparison incomplete.
Accelerator comparisons disable CPU fallback by default. If a valid model
needs CPU shape/control nodes, use `--allow-cpu-fallback` explicitly and
inspect the provider events and per-node trace for both builds; CPU-only
execution still fails. OpenVINO's ORT provider name does not prove which
physical device an OpenVINO partition used; verify that separately.

Host time includes input/output movement and synchronization. CUDA-bound
time (`-g`) excludes I/O binding setup but includes execution, submission
and stream synchronization, and may still include transfers. Neither is
isolated kernel time. Capture Nsight Systems on separate invocations with
`--trace=cuda`; report `cuda_gpu_kern_sum` and `cuda_gpu_mem_time_sum`
independently. Do not subtract host and CUDA-bound medians to infer copy
time or compare profiled and unprofiled latencies.

## Continue the other experiments

- **CPU:** Build `8b2903f2bb` and `1148d6f8fa` without GPU providers. In a
  disposable baseline worktree, use
  `git restore --source=1148d6f8fa -- cmake/onnxruntime_unittests.cmake onnxruntime/test/onnx/microbenchmark/glue_ops.cc`
  to give both builds the same `BM_GlueOp` driver, and pass
  `--build_micro_benchmarks` to the build script. Use
  `onnxruntime_benchmark --benchmark_filter=BM_GlueOp --benchmark_out_format=json`
  with distinct `--benchmark_out` files in ABBA order. Repeat by shape and
  thread count if unchanged LayerNorm/RMSNorm controls drift. Recheck
  single-thread `32x4096` BatchNorm and outer Pad before claiming CPU
  regressions. Parent Where is expected to fail the new noncanonical NaN
  and signed-zero bit-preservation cases if using the candidate test driver.
- **CUDA CumSum:** Repeat the kernel width/stride/lane sweep on the new
  GPU using the [synthetic benchmark](README.md) and profile the
  `1024x257x1` int32 host regression separately. For real models inspect
  float/int32 CumSum nodes, direction, exclusivity, and the axis stride.
  Keep the existing CUDA Where/Pad/Cast and cuDNN norm kernels unless a
  device profile identifies an actual bottleneck.
- **CUDA fusions:** Build each candidate with `--build_wheel` into a
  separate environment and import that source-built CUDA package. The
  fixed-shape correctness and timing driver needs NumPy and ONNX as well.
  Set `CUDART_LIBRARY` to the matching runtime file (`libcudart.so.*` or
  `cudart64_*.dll`) and run:

  ```bash
  python "$tools/bench_cuda_fusion.py" skip-rmsnorm --cudart "$CUDART_LIBRARY"
  python "$tools/bench_cuda_fusion.py" swiglu --cudart "$CUDART_LIBRARY"
  ```

  Run each line in its corresponding environment. The script asserts
  optimized node types and output parity. For kernel-only Nsight runs,
  add `--kernel-probe disabled` or `--kernel-probe enabled` and use
  `--capture-range=cudaProfilerApi --capture-range-end=stop`. For a real
  model use the same perftest binary for both variants, `--opt-level 2`,
  and `--candidate-config ep.cuda.enable_skip_rms_norm_fusion=1` or
  `--candidate-config ep.cuda.enable_swiglu_projection_fusion=1` on the
  matching branch. Save the optimized graphs with separate `-u` runs to
  confirm the fusion actually fired. Do not enable either globally on the
  strength of synthetic kernel measurements. SkipRMSNorm stays FP16-only.
- **WebGPU:** Build native Dawn with `--use_webgpu` at the three refs in
  the table. Use the same physical GPU and backend for all variants;
  verify the adapter (D3D12 on Windows or hardware Vulkan on Linux). Use
  the [retained-device runner](README.md) to reproduce calibrated Windows
  dispatch timings. For a corpus, use `compare_models.py --provider
  webgpu` and a matching native build. Check fractional float and exact
  int32 results around 256/257 before changing the crossover. Test
  contiguous and strided scans independently. Evaluate NCHW vs NHWC on
  whole model subgraphs; the isolated BatchNorm gain is not a global
  layout recommendation.
- **OpenVINO GPU/NPU:** Use the [native SDK and ORT placement probes](README.md).
  Check `EXECUTION_DEVICES` and run ReLU and MatMul controls before a larger
  matrix. Benchmark compile, first inference and sustained inference
  separately. A VM without Intel GPU/NPU passthrough cannot validate those
  targets. The laptop NPU failed in Level Zero compilation; NVIDIA VM
  results do not resolve that blocker.
