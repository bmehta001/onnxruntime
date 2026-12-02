// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

#include "extracted_kernels.cuh"

#define CHECK(call)                                                       \
  do {                                                                    \
    auto error = (call);                                                  \
    if (error != cudaSuccess) {                                           \
      std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
      std::exit(1);                                                       \
    }                                                                     \
  } while (false)

template <typename T>
void Measure(cudaStream_t stream, int outer, int width, int inner, bool exclusive, bool reverse) {
  const int count = outer * width * inner;
  const int lanes = outer * inner;
  T* input;
  T* output;
  CHECK(cudaMalloc(&input, count * sizeof(T)));
  CHECK(cudaMalloc(&output, count * sizeof(T)));
  std::vector<T> host_input(count), host_output(count);
  std::mt19937 rng(4003);
  for (auto& sample : host_input) {
    const int value = static_cast<int>(rng() % 6001) - 3000;
    sample = std::is_same_v<T, float> ? static_cast<T>(value / 997.0f) : static_cast<T>(value);
  }
  CHECK(cudaMemcpyAsync(input, host_input.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
  auto launch = [&](int version) {
    using AccT = std::conditional_t<std::is_same_v<T, int32_t>, uint32_t, T>;
    if (version == 0) {
      _CumSumKernel<T><<<(count + 255) / 256, 256, 0, stream>>>(
          input, width, inner, output, count, exclusive, reverse);
    } else if (version == 1) {
      _CumSumBlockKernel<AccT, 128><<<lanes, 128, 0, stream>>>(
          reinterpret_cast<const AccT*>(input), reinterpret_cast<AccT*>(output), width, inner, exclusive, reverse);
    } else {
      _CumSumBlockKernel<AccT, 256><<<lanes, 256, 0, stream>>>(
          reinterpret_cast<const AccT*>(input), reinterpret_cast<AccT*>(output), width, inner, exclusive, reverse);
    }
  };

  const int batch = std::clamp(80000000 / (static_cast<int64_t>(width) * count), int64_t{12}, int64_t{128});
  constexpr int rounds = 9;
  constexpr int variants = 3;
  cudaGraphExec_t executable[variants];
  double max_error[variants] = {};
  cudaEvent_t start, finish;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&finish));
  for (int version = 0; version < variants; ++version) {
    launch(version);
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(host_output.data(), output, count * sizeof(T), cudaMemcpyDeviceToHost));
    for (int lane = 0; lane < lanes; ++lane) {
      double sum = 0;
      for (int step = 0; step < width; ++step) {
        const int pos = (lane / inner * width + (reverse ? width - 1 - step : step)) * inner + lane % inner;
        if (!exclusive) sum += host_input[pos];
        const double error = std::abs(host_output[pos] - sum);
        max_error[version] = std::max(max_error[version], error);
        if (error > (std::is_same_v<T, float> ? 0.006 + 5e-6 * std::abs(sum) : 0)) {
          std::fprintf(stderr, "Accuracy failure: variant=%d %dx%dx%d e=%d r=%d pos=%d error=%.9g\n",
                       version, outer, width, inner, exclusive, reverse, pos, error);
          std::exit(2);
        }
        if (exclusive) sum += host_input[pos];
      }
    }
    cudaGraph_t graph;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < batch; ++i) launch(version);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&executable[version], graph, 0));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaGraphLaunch(executable[version], stream));
    CHECK(cudaStreamSynchronize(stream));
  }
  for (int round = 0; round < rounds; ++round) {
    for (int j = 0; j < variants; ++j) {
      int version = (round + (round % 2 ? variants - 1 - j : j)) % variants;
      CHECK(cudaEventRecord(start, stream));
      CHECK(cudaGraphLaunch(executable[version], stream));
      CHECK(cudaEventRecord(finish, stream));
      CHECK(cudaEventSynchronize(finish));
      float ms = 0;
      CHECK(cudaEventElapsedTime(&ms, start, finish));
      std::printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%.5f,%.9g\n",
                  std::is_same_v<T, float> ? "float32" : "int32", outer, width, inner, exclusive, reverse,
                  version == 0 ? 0 : (version == 1 ? 128 : 256), round, batch, ms * 1000 / batch, max_error[version]);
    }
  }
  for (auto exec : executable) CHECK(cudaGraphExecDestroy(exec));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(finish));
  CHECK(cudaFree(input));
  CHECK(cudaFree(output));
}

int main() {
  cudaDeviceProp property{};
  CHECK(cudaGetDeviceProperties(&property, 0));
  int driver = 0, runtime = 0;
  CHECK(cudaDriverGetVersion(&driver));
  CHECK(cudaRuntimeGetVersion(&runtime));
  std::fprintf(stderr, "%s sm%d%d, %d SMs, CUDA driver version %d runtime %d\n",
               property.name, property.major, property.minor, property.multiProcessorCount, driver, runtime);
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::puts("dtype,outer,width,inner,exclusive,reverse,block,round,batch,device_us,max_abs_error");
  constexpr int shapes[][3] = {
      {1, 16, 1},
      {1, 32, 1},
      {1, 64, 1},
      {1, 127, 1},
      {1, 128, 1},
      {1, 255, 1},
      {1, 256, 1},
      {1, 257, 1},
      {1, 513, 1},
      {1, 8192, 1},
      {1, 521, 3},
      {1, 513, 16},
      {1, 513, 32},
      {1, 513, 128},
      {1, 513, 256},
      {32, 127, 1},
      {32, 128, 1},
      {32, 513, 1},
      {1024, 127, 1},
      {1024, 128, 1},
      {1024, 257, 1},
      {128, 257, 4},
      {256, 257, 8},
      {4, 513, 32},
      {64, 2048, 1},
      {1024, 1024, 1},
  };
  for (const auto& shape : shapes) {
    for (bool reverse : {false, true}) {
      for (bool exclusive : {false, true}) {
        Measure<float>(stream, shape[0], shape[1], shape[2], exclusive, reverse);
        Measure<int32_t>(stream, shape[0], shape[1], shape[2], exclusive, reverse);
      }
    }
  }
  CHECK(cudaStreamDestroy(stream));
}
