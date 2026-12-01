// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "core/graph/onnx_protobuf.h"
#include "core/session/onnxruntime_cxx_api.h"

namespace {

enum class GlueOp {
  Where,
  CumSum,
  Pad,
  Cast,
  InstanceNormalization,
  BatchNormalization,
  LayerNormalization,
  RMSNormalization
};

const char* OpName(GlueOp op) {
  constexpr std::array names{"Where", "CumSum", "Pad", "Cast", "InstanceNormalization",
                             "BatchNormalization", "LayerNormalization", "RMSNormalization"};
  return names[static_cast<size_t>(op)];
}

void BM_GlueOp(benchmark::State& state, GlueOp op) {
  const int64_t rows = state.range(0);
  const int64_t width = state.range(1);
  const int threads = static_cast<int>(state.range(2));
  const int variant = static_cast<int>(state.range(3));
  const std::vector<int64_t> shape{rows, width};
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(9);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(23);
  auto* graph = model.mutable_graph();
  graph->set_name("glue-op");
  auto* node = graph->add_node();
  node->set_op_type(OpName(op));
  node->add_output("output");

  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<Ort::Value> inputs;
  std::vector<const char*> names;
  const auto add_input = [&](const char* name, const std::vector<int64_t>& dims,
                             ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    auto* value_info = graph->add_input();
    value_info->set_name(name);
    auto* tensor_type = value_info->mutable_type()->mutable_tensor_type();
    tensor_type->set_elem_type(type);
    auto* tensor_shape = tensor_type->mutable_shape();
    for (int64_t dim : dims) {
      tensor_shape->add_dim()->set_dim_value(dim);
    }
    node->add_input(name);
    names.push_back(name);
    auto& value = inputs.emplace_back(Ort::Value::CreateTensor(allocator, dims.data(), dims.size(), type));
    const size_t count = value.GetTensorTypeAndShapeInfo().GetElementCount();
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
      auto* data = value.GetTensorMutableData<bool>();
      for (size_t i = 0; i < count; ++i) {
        data[i] = i % 3 != 0;
      }
    } else {
      auto* data = value.GetTensorMutableData<float>();
      for (size_t i = 0; i < count; ++i) {
        data[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.125f;
      }
    }
  };
  const auto add_ints = [&](const char* name, const std::vector<int64_t>& dims,
                            const std::vector<int64_t>& data) {
    auto* tensor = graph->add_initializer();
    tensor->set_name(name);
    tensor->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    for (int64_t dim : dims) {
      tensor->add_dims(dim);
    }
    for (int64_t value : data) {
      tensor->add_int64_data(value);
    }
    node->add_input(name);
  };
  const auto add_attr = [&](const char* name, int64_t value) {
    auto* attr = node->add_attribute();
    attr->set_name(name);
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    attr->set_i(value);
  };
  ONNXTensorElementDataType output_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  switch (op) {
    case GlueOp::Where:
      add_input("condition", variant == 3 ? std::vector<int64_t>{rows, 1} : shape,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
      add_input("X", variant == 1 ? std::vector<int64_t>{} : shape);
      add_input("Y", variant == 2 ? std::vector<int64_t>{} : shape);
      break;
    case GlueOp::CumSum:
      add_input("X", shape);
      add_ints("axis", {}, {variant & 1});
      add_attr("exclusive", (variant >> 1) & 1);
      add_attr("reverse", (variant >> 2) & 1);
      break;
    case GlueOp::Pad:
      add_input("X", shape);
      add_ints("pads", {4}, {variant == 2 ? 3 : 0, variant == 1 ? -7 : 7, variant == 2 ? 9 : 0, 9});
      break;
    case GlueOp::Cast:
      add_input("X", shape);
      output_type = variant == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 : ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
      add_attr("to", output_type);
      break;
    case GlueOp::InstanceNormalization:
      // InstanceNorm requires rank >= 3; view the matrix as N=1, C=rows, W=width.
      add_input("X", {1, rows, width});
      add_input("scale", {rows});
      add_input("bias", {rows});
      break;
    case GlueOp::BatchNormalization:
      add_input("X", {1, rows, width});
      add_input("scale", {rows});
      add_input("bias", {rows});
      add_input("mean", {rows});
      add_input("variance", {rows});
      std::fill_n(inputs.back().GetTensorMutableData<float>(), static_cast<size_t>(rows), 1.0f);
      break;
    case GlueOp::LayerNormalization:
    case GlueOp::RMSNormalization:
      add_input("X", shape);
      add_input("scale", {width});
      add_attr("axis", -1);
      break;
  }
  auto* output = graph->add_output();
  output->set_name("output");
  output->mutable_type()->mutable_tensor_type()->set_elem_type(output_type);

  const std::string serialized = model.SerializeAsString();
  Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "glue-op-benchmark");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(threads);
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  Ort::Session session(env, serialized.data(), serialized.size(), options);
  constexpr const char* output_names[]{"output"};
  Ort::Value result{nullptr};
  Ort::RunOptions run_options;
  for (int i = 0; i < 10; ++i) {
    session.Run(run_options, names.data(), inputs.data(), inputs.size(), output_names, &result, 1);
  }
  for (auto _ : state) {
    session.Run(run_options, names.data(), inputs.data(), inputs.size(), output_names, &result, 1);
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * rows * width);
}

void GlueArgs(benchmark::Benchmark* benchmark, int variants) {
  for (int threads : {1, 4}) {
    for (const auto& shape : {std::array<int64_t, 2>{1, 64}, {32, 4096}, {256, 4096}}) {
      for (int variant = 0; variant < variants; ++variant) {
        benchmark->Args({shape[0], shape[1], threads, variant});
      }
    }
  }
  benchmark->ArgNames({"rows", "width", "threads", "variant"})->UseRealTime()->Unit(benchmark::kMicrosecond);
}

BENCHMARK_CAPTURE(BM_GlueOp, Where, GlueOp::Where)->Apply([](auto* b) { GlueArgs(b, 4); });
BENCHMARK_CAPTURE(BM_GlueOp, CumSum, GlueOp::CumSum)->Apply([](auto* b) { GlueArgs(b, 8); });
BENCHMARK_CAPTURE(BM_GlueOp, Pad, GlueOp::Pad)->Apply([](auto* b) { GlueArgs(b, 3); });
BENCHMARK_CAPTURE(BM_GlueOp, Cast, GlueOp::Cast)->Apply([](auto* b) { GlueArgs(b, 2); });
BENCHMARK_CAPTURE(BM_GlueOp, InstanceNormalization, GlueOp::InstanceNormalization)
    ->Apply([](auto* b) { GlueArgs(b, 1); });
BENCHMARK_CAPTURE(BM_GlueOp, BatchNormalization, GlueOp::BatchNormalization)
    ->Apply([](auto* b) { GlueArgs(b, 1); });
BENCHMARK_CAPTURE(BM_GlueOp, LayerNormalization, GlueOp::LayerNormalization)
    ->Apply([](auto* b) { GlueArgs(b, 1); });
BENCHMARK_CAPTURE(BM_GlueOp, RMSNormalization, GlueOp::RMSNormalization)
    ->Apply([](auto* b) { GlueArgs(b, 1); });

}  // namespace
