// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "onnxruntime_cxx_api.h"
#include <webgpu/webgpu.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace onnxruntime::webgpu {
WGPUDevice GetDevice(int context_id);
}

double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

Ort::SessionOptions Options(std::string layout, bool preserve_device = false) {
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
  so.AddConfigEntry("session.intra_op.allow_spinning", "0");
  if (!layout.empty()) {
    so.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    if (preserve_device) so.AddConfigEntry("ep.webgpuexecutionprovider.preserveDevice", "1");
    so.AppendExecutionProvider("WebGPU", {{"powerPreference", "high-performance"}, {"preferredLayout", layout}});
  }
  return so;
}

std::vector<const char*> Pointers(const std::vector<Ort::AllocatedStringPtr>& names) {
  std::vector<const char*> result;
  for (const auto& name : names) result.push_back(name.get());
  return result;
}

int main(int argc, char** argv) {
  if (argc < 3 || argc > 6) return 1;
  const std::string_view mode = argc >= 4 ? argv[3] : "timing";
  const bool preserve_device = argc == 6;
  if (preserve_device && std::string_view(argv[5]) != "--preserve-device") return 1;
  const bool scan_profile = mode == "scan-profile";
  const bool collect_profile = mode == "profile" || scan_profile;
  const bool check_only = mode == "check";
  if (!collect_profile && !check_only && mode != "timing") return 1;
  const std::string_view filter = argc >= 5 ? argv[4] : "";
  const fs::path profiles(argv[2]);
  fs::create_directories(profiles);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "webgpu-glue");
  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<fs::path> paths;
  for (const auto& entry : fs::directory_iterator(argv[1])) {
    const auto name = entry.path().stem().string();
    if (entry.path().extension() == ".onnx" &&
        name.find(filter) != std::string::npos &&
        (!scan_profile || (name.starts_with("cumsum-1-") && name.ends_with("e0r0") &&
                           name.find("-axis") == std::string::npos)) &&
        (name.find("-1-") != std::string::npos || name.starts_with("cumsum-6-")) &&
        (!name.starts_with("cumsum-") || name.find("-axis") != std::string::npos ||
         name.find("x257x1") != std::string::npos ||
         name.find("x255x1") != std::string::npos || name.find("x256x1") != std::string::npos ||
         name.find("x521x3") != std::string::npos || name.find("x8192x1") != std::string::npos ||
         name.find("x257x4") != std::string::npos || name.find("x513x32") != std::string::npos)) {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) {
    std::cerr << "No models matched " << filter << std::endl;
    return 2;
  }
  bool log_adapter = true;
  const int rounds = collect_profile || check_only ? 1 : 2;
  std::cout << "model,layout,round,create_us,first_run_us,median_us,p10_us,p90_us,max_abs_error,status" << std::endl;
  for (const auto& path : paths) {
    Ort::Session cpu(env, path.c_str(), Options(""));
    std::vector<Ort::AllocatedStringPtr> input_names, output_names;
    std::vector<Ort::Value> inputs;
    for (size_t i = 0; i < cpu.GetInputCount(); ++i) {
      input_names.push_back(cpu.GetInputNameAllocated(i, allocator));
      const auto type_info = cpu.GetInputTypeInfo(i);
      auto tensor = type_info.GetTensorTypeAndShapeInfo();
      auto shape = tensor.GetShape();
      auto type = tensor.GetElementType();
      auto value = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), type);
      for (size_t j = 0; j < tensor.GetElementCount(); ++j) {
        int sample = static_cast<int>((j * 1717 + i * 7) % 97) - 48;
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) value.GetTensorMutableData<float>()[j] = sample / 997.0f;
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) value.GetTensorMutableData<int32_t>()[j] = sample;
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) value.GetTensorMutableData<bool>()[j] = (sample & 1);
      }
      inputs.push_back(std::move(value));
    }
    output_names.push_back(cpu.GetOutputNameAllocated(0, allocator));
    const auto in = Pointers(input_names);
    const auto out = Pointers(output_names);
    const auto invoke = [&](Ort::Session& s) {
      return s.Run(Ort::RunOptions{nullptr}, in.data(), inputs.data(), in.size(), out.data(), out.size());
    };
    const auto expected = invoke(cpu);
    for (int round = 0; round < rounds; ++round) {
      for (int l = 0; l < 2; ++l) {
        const std::string layout = ((round + l) % 2 == 0) ? "NHWC" : "NCHW";
        const auto key = path.stem().string() + "-" + layout;
        try {
          auto so = Options(layout, preserve_device);
          if (collect_profile) {
            const auto prefix = profiles / key;
            so.EnableProfiling(prefix.c_str());
          }
          const auto start = Clock::now();
          Ort::Session session(env, path.c_str(), so);
          const auto construction = Elapsed(start);
          if (log_adapter) {
            WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
            if (wgpuDeviceGetAdapterInfo(onnxruntime::webgpu::GetDevice(0), &info) == WGPUStatus_Success) {
              std::cerr << "Dawn adapter: " << std::string(info.description.data, info.description.length)
                        << "; vendor=" << info.vendorID << "; device=" << info.deviceID
                        << "; backend=" << info.backendType << "; type=" << info.adapterType << std::endl;
              wgpuAdapterInfoFreeMembers(info);
              log_adapter = false;
            }
          }
          const auto begin = Clock::now();
          const auto actual = invoke(session);
          const auto first = Elapsed(begin);
          if (collect_profile) {
            for (int i = 0; i < (scan_profile ? 30 : 2); ++i) invoke(session);
            session.EndProfilingAllocated(allocator);
            continue;
          }
          double max_error = 0;
          auto tensor = expected[0].GetTensorTypeAndShapeInfo();
          for (size_t n = 0; n < tensor.GetElementCount(); ++n) {
            double a = 0, e = 0;
            switch (tensor.GetElementType()) {
              case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                a = actual[0].GetTensorData<float>()[n];
                e = expected[0].GetTensorData<float>()[n];
                break;
              case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
                a = actual[0].GetTensorData<Ort::Float16_t>()[n].ToFloat();
                e = expected[0].GetTensorData<Ort::Float16_t>()[n].ToFloat();
                break;
              case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                a = actual[0].GetTensorData<int32_t>()[n];
                e = expected[0].GetTensorData<int32_t>()[n];
                if (a != e) throw std::runtime_error("int32 reference mismatch");
                break;
              default:
                throw std::runtime_error("unexpected output dtype");
            }
            const double error = std::abs(a - e);
            if (!std::isfinite(a) || error > 0.0005 + 0.005 * std::abs(e)) {
              throw std::runtime_error("floating-point reference mismatch");
            }
            max_error = std::max(max_error, error);
          }
          std::vector<double> samples(31, 0.0);
          if (!check_only) {
            for (int i = 0; i < 10; ++i) invoke(session);
            for (double& sample : samples) {
              const auto time = Clock::now();
              invoke(session);
              sample = Elapsed(time);
            }
            std::sort(samples.begin(), samples.end());
          }
          std::cout << path.stem().string() << ',' << layout << ',' << round << ',' << construction << ','
                    << first << ',' << samples[15] << ',' << samples[3] << ',' << samples[27] << ','
                    << max_error << ",ok" << std::endl;
        } catch (const std::exception& error) {
          std::cerr << key << ' ' << error.what() << std::endl;
          std::cout << path.stem().string() << ',' << layout << ',' << round << ",,,,,,,failed" << std::endl;
          return 3;
        }
      }
    }
  }
}
