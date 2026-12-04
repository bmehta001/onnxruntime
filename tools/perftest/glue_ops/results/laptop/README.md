# December 2026 Windows laptop evidence

These are measurements from one shared AC-powered machine, not acceptance
thresholds. See the [VM handoff](../../VM_HANDOFF.md) for exact source refs,
fixtures, and follow-up commands. There is no VM result in this directory.

| Component | Configuration |
| --- | --- |
| Host | Windows 11 x64 build 26508; Intel Core i7-13800H, 14 cores / 20 logical processors |
| CUDA | RTX 4050 Laptop, sm89, 20 SMs; NVIDIA driver 591.55; CUDA 13.5.37 toolkit, API 13.1 on the measured host; cuDNN 9.28.1.4 |
| WebGPU | Native Dawn D3D12 on RTX 4050 Laptop, PCI `10de:28a1`, driver `32.0.15.9155`; not lavapipe |
| Intel hardware | Iris Xe `8086:a7a0`, driver `32.0.101.7085`; AI Boost NPU `8086:6240`, driver `31.0.100.2016` |
| Build and vendor tools | MSVC 14.52.37025, CMake 4.4.4; OpenVINO SDK 2025.4.1, ORT OpenVINO 1.24.1, DirectML 1.24.4 |

Builds were local Release differential relinks against common objects, not
downloaded CI builds. CPU used one or four intra-op threads and one inter-op
thread. CUDA ORT and WebGPU used one thread each; native vendor probes used
the SDK latency hint and default thread settings, whereas ORT OpenVINO used
one inter/intra and provider thread. No drivers were changed.

## Result summary

| Area | Measured result and limitations |
| --- | --- |
| CPU | 268 candidate passes, 266 on the parent with two expected Where bit-preservation failures. Tighter four-thread ABBA per-op median speedups: Where 8.98x, CumSum 3.26x, Cast 2.60x, InstanceNorm 2.52x, BatchNorm 2.30x, Pad 1.05x. Whole-matrix controls drifted up to 41%; tighter controls were 0.96x LayerNorm and 1.06x RMSNorm. Targeted single-thread `32x4096` BatchNorm was 99.5 -> 116.3 us with overlapping ranges; unresolved, not a proven regression. |
| CUDA CumSum | 288 baseline and 290 candidate passes. Float32/int32 device sweep: 24.85-28.73x kernel at `1024x1024x1` across the eight attribute/dtype combinations. Int32 exact; largest finite float absolute error vs double reference 5.1534e-4 -> 5.5394e-5. Up to 2.22x host speedup; int32 `1024x257x1` host 1.825 -> 2.111 ms despite device-resident 172.3 -> 126.1 us and kernel 73.05 -> 17.66 us. Copy medians in a separate trace were 99.09 -> 96.42 us H2D and 122.77 -> 129.82 us D2H. |
| Other CUDA ops | The large broadcast Where, spatial Pad, and float32-to-float16 Cast dispatches measured 17.54, 30.51, and 6.05 us. InstanceNorm used cuDNN statistics (20.13 us) then apply (29.06 us); BatchNorm used cuDNN flat NCHW (8.90 us). I/O and host effects dominated these traces. No new kernels were justified. |
| CUDA opt-in fusions | 9 SkipRMSNorm and 21 SwiGLU tests passed with no skips. FP16 `[1,32,4096]` residual RMS norm summed kernel median: 5.600 -> 2.336 us (2.40x). FP16 `M=1,K=1024,N=3072` 4-bit SwiGLU: 14.720 -> 13.440 us (1.10x). Device-stream ratios were 1.20-1.41x and 0.83-1.30x respectively; host ratios were 0.91-1.13x and 0.78-1.09x. Keep both off by default. FP32 was excluded from SkipRMSNorm after a real extreme-scale case produced an overflow only in the fused path. |
| Native WebGPU CumSum | 33 provider tests passed, 2 CUDA-only skips. 704 timing/accuracy rows per variant and 48 additional arbitrary-axis checks. All int32 exact; fractional float32 maximum absolute error vs CPU was 3.74764e-6 (quadratic), 1.29640e-6 (256x1), 1.08033e-6 (64x8). All 96 calibrated traces verified placement. Host median ratio across model/layout pairs was 1.03x (0.58-1.61x) vs 256x1. The rejected 64x8 strided variant slowed `128x257x4` from 15-16 to 18 us; final keeps 256x1 for strided scans and the old path through width 256. |
| Other WebGPU ops | Native strict correctness covered 304 initial runs across CumSum and other glue ops, two layouts and two rounds. Large `4x64x64x64` float32 BatchNorm NCHW removed 2 transposes (111 -> 13 us summed GPU dispatch, 9.273 -> 8.269 ms host). The large short graph was 15.955 -> 12.708 ms host; broadcast Where dispatch was about 73 us at either layout. This is measured configuration tuning, not a global recommendation. |
| OpenVINO GPU | Native Iris Xe passed 30/30 model/precision cases (`GPU.0`); strict ORT passed 26/34. Small-graph partition rules filter eight standalone Cast/Pad cases; both run as part of the composed graph. Native NVIDIA `GPU.1` passed 14/30, with FP16 failures including vendor reorder errors. No ORT-side patch passed an A/B acceptance test. |
| NPU | Native OpenVINO 0/30, ORT OpenVINO 0/34 (including ReLU and MatMul controls); 8 were rejected before compilation, others failed Level Zero compilation. Error codes include invalid argument, out-of-host-memory, and unknown; the reported memory code does not prove host RAM exhaustion. DirectML did not expose a usable NPU. No accelerator inference or latency was measured. |

Calibrated WebGPU dispatch medians (float32 inclusive forward):

| `outer x width x inner` | Quadratic (us) | 256x1 (us) | Refined (us) |
| --- | --- | --- | --- |
| `1x255x1`, `1x256x1` | 8 | 8 | 8 |
| `1x257x1` | 9 | 4 | 3 |
| `1024x257x1` | 115 | 29 | 10 |
| `1x8192x1` | 216 | 27 | 13 |
| `128x257x4` | 55 | 15-16 | 16 |
| `4x513x32` | 53 | 13 | 13 |

For WebGPU host-visible medians, `1024x257x1` NCHW improved
3.319 -> 2.681 ms with overlapping session ranges. `1x257x1` NHWC rose
1.183 -> 1.812 ms, while the unchanged width-256 NHWC control also rose
1.177 -> 1.677 ms. The GPU timings do not establish a host improvement.
Host time includes submission, synchronization and transfers; only the
CUDA traces isolated transfer duration. Device/context teardown and cold
Dawn outliers were excluded from the retained-device WebGPU comparison.

## Evidence files

- `cpu-glue-median-us.csv`, `cpu-glue-median-us-tight.csv`: the whole-matrix
  and tighter ABBA runs of the same 126 cases, including unchanged
  normalization controls, with per-process medians. `cpu-single-thread-summary.txt`
  is the focused eight-process follow-up.
- `cuda-device-summary.csv`: median/p10/p90 CUDA graph replay times per
  launch in microseconds, across nine interleaved rounds. Compares 128 and
  256 threads to the original kernel over axis, lane count, stride, mode
  and dtype. Integer rows are exact; finite float reference is double.
- `cuda-pair-timings.jsonl`, `cuda-other-timings.jsonl`: three strict ORT
  rounds, 61 measured invocations per process with the first 10 dropped.
  `host_or_device=device` is CUDA-bound execution, **not** kernel time.
  The other-ops measurements characterize the baseline only.
- `cuda-fusion-timings.jsonl`: six cases per fusion with nine interleaved
  samples, 20 warmups, exact expected optimized node types, and output
  comparisons. CUDA stream event durations also include submission gaps.
  The independent Nsight kernel probes captured 51 device-resident runs.
- `webgpu-scan-timings.csv`: all retained-device timing and correctness
  rows, including both layouts, inclusive/exclusive and forward/reverse,
  axes 0, -1, -2, and float32 (`1`) / int32 (`6`). `process_round`
  distinguishes the interleaved batches; `round` is the session within
  each batch. `webgpu-scan-dispatch.csv`: the 96 trace summaries, each
  based on 30 calibrated dispatches after discarding the first. Durations
  are in microseconds and ranges are min/max, not percentiles.
- `webgpu-other-timings.csv`: separate initial two-layout host timing
  for Where, Pad, Cast, InstanceNorm, BatchNorm and the short graph.
  Do not pool it with the retained-device scan benchmark.
- `openvino-native.csv`, `openvino-ort.jsonl`: native device-confirmed
  successes and ORT placement/latency records (10 warmups, 51 samples).
  Vendor failures are reduced to a reason code instead of reproducing
  local SDK logs. These are diagnostic results, not before/after timings.

Only generated fixture identifiers, public source refs, measured values
and coarse failure reasons are included. No model weights, trace
attachments, build binaries, or machine-local paths are needed to continue.
