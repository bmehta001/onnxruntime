// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <openvino/openvino.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  ov::Core core;
  auto devices = core.get_available_devices();
  std::cerr << "OpenVINO " << ov::get_openvino_version().buildNumber << '\n';
  for (const auto& device : devices) {
    std::cerr << device << ": " << core.get_property(device, ov::device::full_name) << '\n';
  }
  std::vector<fs::path> paths;
  for (const auto& item : fs::directory_iterator(argv[1])) {
    const auto name = item.path().stem().string();
    if (item.path().extension() == ".onnx" &&
        (!name.starts_with("cumsum-") || name.find("x257x1-e0r0") != std::string::npos ||
         name.find("x521x3-e1r1") != std::string::npos)) {
      paths.push_back(item.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  std::cout << "device,model,compile_us,first_infer_us,median_us,p10_us,p90_us,profile_node_us,execution_devices\n";
  for (const auto& device : devices) {
    if (!device.starts_with("GPU") && !device.starts_with("NPU")) continue;
    for (const auto& path : paths) {
      try {
        auto model = core.read_model(path.string());
        const auto start = Clock::now();
        auto compiled = core.compile_model(model, device, ov::enable_profiling(true),
                                           ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        const double compile_us = Elapsed(start);
        auto request = compiled.create_infer_request();
        const auto placement = compiled.get_property(ov::execution_devices);
        for (size_t i = 0; i < model->inputs().size(); ++i) {
          auto tensor = request.get_input_tensor(i);
          const auto size = tensor.get_size();
          const auto type = tensor.get_element_type();
          for (size_t j = 0; j < size; ++j) {
            const int v = static_cast<int>(j % 31) - 15;
            if (type == ov::element::f32) tensor.data<float>()[j] = v / 31.0f;
            if (type == ov::element::f16) tensor.data<ov::float16>()[j] = ov::float16(v / 31.0f);
            if (type == ov::element::i32) tensor.data<int32_t>()[j] = v;
            if (type == ov::element::boolean) tensor.data<bool>()[j] = (j % 2 == 0);
          }
        }
        const auto cold = Clock::now();
        request.infer();
        const double first_us = Elapsed(cold);
        for (int i = 0; i < 10; ++i) request.infer();
        std::vector<double> samples;
        std::vector<double> node_times;
        samples.reserve(51);
        node_times.reserve(51);
        for (int i = 0; i < 51; ++i) {
          const auto begin = Clock::now();
          request.infer();
          samples.push_back(Elapsed(begin));
          double profile_us = 0;
          for (const auto& p : request.get_profiling_info()) {
            if (p.status == ov::ProfilingInfo::Status::EXECUTED) profile_us += p.real_time.count();
          }
          node_times.push_back(profile_us);
        }
        std::sort(samples.begin(), samples.end());
        std::sort(node_times.begin(), node_times.end());
        std::cout << std::fixed << std::setprecision(2) << device << ',' << path.stem().string() << ','
                  << compile_us << ',' << first_us << ',' << samples[25] << ',' << samples[5] << ','
                  << samples[45] << ',' << node_times[25] << ',';
        for (const auto& id : placement) std::cout << id << ';';
        std::cout << std::endl;
      } catch (const std::exception& e) {
        std::cerr << device << " " << path.stem().string() << ": " << e.what() << '\n';
      }
    }
  }
}
