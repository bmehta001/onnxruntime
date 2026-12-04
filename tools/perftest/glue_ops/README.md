# Glue-op profiling

For a fresh GPU VM, start with the [VM handoff](VM_HANDOFF.md). It pins the
source revisions, covers Linux and Windows source builds, and describes the
portable A/B runner for real model corpora. The [laptop results](results/laptop/README.md)
record the measurements and limitations to carry forward.

These standalone tools generate fixed ONNX models and measure Where, Pad, Cast,
CumSum, InstanceNormalization, BatchNormalization, and a short composition.
They do not change the normal ONNX Runtime build. Run one accelerator suite at
a time. Do not compare profiled latency with unprofiled latency. The commands
below reproduce the original Windows-specific probes.

From the repository root in PowerShell:

```powershell
$tools = (Resolve-Path .\tools\perftest\glue_ops).Path
$env:ORT_GLUE_RESULTS = Join-Path (Get-Location) 'build\glue-ops'
$out = $env:ORT_GLUE_RESULTS
python "$tools\make_models.py"
python "$tools\measure_ort.py" cpu
```

By default the tools look for sibling worktrees under `.worktrees`. Set
`ORT_GLUE_CUDA_SOURCE` to the CUDA candidate checkout (tested with `54bc9c36c1`),
`ORT_GLUE_CUDA_BASELINE` to its baseline ref (default `e33b295a7b`), and
`ORT_GLUE_CUDA_CACHE` to a matching CUDA Release CMake directory containing the
VS projects and built objects. Set `CUDA_PATH` and `CUDNN_PATH` to the toolkit
and cuDNN roots. The relinker uses MSBuild command logs and expects the CUDA
provider DLL, provider tests, and `onnxruntime_perf_test` to have been built.
Run the relinker in an x64 Visual Studio Developer PowerShell:

```powershell
python "$tools\relink_cuda.py" cuda-baseline
python "$tools\relink_cuda.py" cuda-candidate
python "$tools\relink_cuda.py" cuda-test
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDNN_PATH\bin;$env:PATH"
$filter = '--gtest_filter=CumSumTest.*:WhereOpTest.*:PadOpTest.*:CastOpTest.*:InstanceNormalizationOpTest.*:BatchNorm*.*'
Push-Location "$out\cuda-baseline"
.\onnxruntime_provider_test.exe $filter
Pop-Location
Push-Location "$out\cuda-candidate"
.\onnxruntime_provider_test_focused.exe $filter
Pop-Location
python "$tools\measure_ort.py" cuda-pair
python "$tools\measure_ort.py" cuda-other
python "$tools\extract_cumsum_kernels.py"
nvcc -std=c++20 -allow-unsupported-compiler -Xcompiler=/Zc:preprocessor -O3 -arch=sm_89 -I "$out" "$tools\measure_cumsum_device.cu" -o "$out\measure_cumsum_device.exe"
& "$out\measure_cumsum_device.exe" | Set-Content -Encoding ascii "$out\cuda-device.csv"
python "$tools\summarize_cuda.py" | Set-Content -Encoding ascii "$out\cuda-device-summary.csv"
python "$tools\profile_cuda.py"
python "$tools\profile_cuda.py" --large-int32
```

Change `-arch` for hardware other than the tested RTX 4050. If Nsight Systems
is installed elsewhere, set `ORT_GLUE_NSYS` to `nsys.exe`. `cuda-pair` alternates
baseline and candidate, separating host I/O from device-resident ORT runs.
CUDA events measure kernel-only execution independently; the optional Nsight
traces independently measure device kernel and transfer activity.

For WebGPU, set `ORT_GLUE_WEBGPU_BUILD` to a native Dawn, WebGPU-enabled
Release CMake directory with `onnxruntime_perf_test` built. Both layouts use
the same archives; the runner disables CPU fallback and checks outputs
against CPU before timing. Run from Developer PowerShell:

```powershell
python "$tools\prepare_webgpu_perf.py" --matrix
msbuild "$out\webgpu-local\measure_webgpu.vcxproj" /m:1 /p:Configuration=Release /p:Platform=x64 /p:TargetName=measure_webgpu "/p:OutDir=$out\webgpu-local\" "/p:IntDir=$out\webgpu-local\matrix-obj\"
python "$tools\run_webgpu.py" timing batchnorm where instancenorm pad cast glue-graph
python "$tools\run_webgpu.py" --timeout 120 timing x255x1 x256x1 x257x1 x257x4 x521x3 x8192x1 x513x32
python "$tools\run_webgpu.py" profile batchnorm where cumsum-1-1x257x1-e0r0 cumsum-1-1x8192x1-e0r0
```

For the retained-device CumSum comparison, build the same Release WebGPU
configuration for `8b2903f2bb` (quadratic), `1148d6f8fa` (256 threads), and
`c9e9f1ee8a` (contiguous float32/int32, 64 threads with eight values each).
Use the project commands above for each CMake directory and put the finished
runner and its DLLs in a separate directory for each variant. With `$binary`
mapping `quadratic`, `published`, and `refined` to those runner paths:

```powershell
python "$tools\make_models.py" --webgpu-axes
python "$tools\run_webgpu.py" --binary $binary.refined --preserve-device check 'cumsum-1-axis' 'cumsum-6-axis'
if ($LASTEXITCODE) { throw 'Refined axis checks failed' }
foreach ($mode in 'scan-profile', 'timing') {
  foreach ($round in 0, 1) {
    $order = if ($round -eq 0) { 'quadratic', 'published', 'refined' } else { 'refined', 'published', 'quadratic' }
    foreach ($variant in $order) {
      python "$tools\run_webgpu.py" --timeout 300 --binary $binary[$variant] --preserve-device `
        --output "$out\$variant-$round" $mode 'cumsum-'
      if ($LASTEXITCODE) { throw "$variant $mode round $round failed" }
    }
  }
}
```

Each timing batch has 352 rows: 88 models, two layout settings, and two
sessions per model/layout. Host timings use 10 warmups and 31 measured
inferences per session. Each `scan-profile` batch emits 16 traces (eight
float32 inclusive-forward models, both layouts). Check the logged Dawn
adapter and the trace node provider; take the median of the 30 calibrated
CumSum dispatches after discarding the first. Host timings include input
and output transfers, submission, and synchronization; dispatch times
do not.

For native OpenVINO, set `$ov` to an extracted official Windows SDK
(tested with stable 2025.4.1). Activate the SDK and compile the probe from
Developer PowerShell:

```powershell
$env:PATH = "$ov\runtime\bin\intel64\Release;$env:PATH"
Push-Location $out
cl /nologo /std:c++20 /EHsc /O2 /I"$ov\runtime\include" "$tools\measure_openvino.cc" /link /LIBPATH:"$ov\runtime\lib\intel64\Release" openvino.lib
.\measure_openvino.exe models 2> openvino.log | Set-Content -Encoding ascii openvino.csv
Pop-Location
```

For the ORT vendor probes, use separate Python 3.13 environments with
`onnxruntime-openvino` 1.24.1 + OpenVINO 2025.4.1, and
`onnxruntime-directml` 1.24.4. The optional `fetch_vendor_wheels.py` pins and
checks the stable wheels before offline install; it requires `uv` and WSL
with `curl`.

```powershell
python "$tools\fetch_vendor_wheels.py"
python "$tools\fetch_vendor_wheels.py" --directml
& "$out\ov-probe-env\Scripts\python.exe" "$tools\profile_openvino_ep.py" GPU.0 NPU
& "$out\dml-probe-env\Scripts\python.exe" "$tools\probe_dml_npu.py"
python "$tools\summarize_glue.py"
```
