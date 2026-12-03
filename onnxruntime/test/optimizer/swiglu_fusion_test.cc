// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <chrono>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "core/framework/tensor.h"
#include "core/graph/graph_utils.h"
#include "core/graph/model.h"
#include "core/graph/model_saving_options.h"
#include "core/optimizer/swiglu_fusion.h"
#include "core/optimizer/graph_transformer_utils.h"
#include "core/optimizer/initializer.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"
#include "test/util/include/test_environment.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/optimizer/graph_transform_test_fixture.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

#if !defined(DISABLE_CONTRIB_OPS)

namespace {

constexpr int64_t kRows = 2;
constexpr int64_t kCols = 8;
constexpr float kAlpha = 1.5f;

struct BuildOptions {
  bool up_first = false;
  bool broadcast_up = false;
  bool extra_gelu_consumer = false;
  const char* ep = kCudaExecutionProvider;
};

// gate -> QuickGelu(alpha) -> Mul <- up
void BuildQuickGeluMul(ModelTestBuilder& builder, const BuildOptions& opts,
                       std::string& gate_name, std::string& up_name) {
  const std::vector<int64_t> shape{kRows, kCols};
  const std::vector<int64_t> up_shape = opts.broadcast_up ? std::vector<int64_t>{1, kCols} : shape;
  NodeArg* gate = builder.MakeInput<float>(shape, -3.0f, 3.0f);
  NodeArg* up = builder.MakeInput<float>(up_shape, -3.0f, 3.0f);
  NodeArg* activated = builder.MakeIntermediate<float>(shape);
  NodeArg* output = builder.MakeOutput<float>(shape);
  gate_name = gate->Name();
  up_name = up->Name();

  Node& quick_gelu = builder.AddNode("QuickGelu", {gate}, {activated}, kMSDomain);
  quick_gelu.AddAttribute("alpha", kAlpha);
  if (opts.up_first) {
    builder.AddNode("Mul", {up, activated}, {output});
  } else {
    builder.AddNode("Mul", {activated, up}, {output});
  }
  if (opts.extra_gelu_consumer) {
    builder.AddNode("Identity", {activated}, {builder.MakeOutput<float>(shape)});
  }

  for (auto& node : builder.graph_.Nodes()) {
    node.SetExecutionProviderType(opts.ep);
  }
}

std::unique_ptr<SwiGluFusion> MakeCudaTransformer() {
  return std::make_unique<SwiGluFusion>(InlinedHashSet<std::string_view>{kCudaExecutionProvider});
}

Status CheckFused(const Graph& graph, const std::string& gate_name, const std::string& up_name) {
  auto op_to_count = CountOpsInGraph(graph);
  ORT_RETURN_IF_NOT(op_to_count["com.microsoft.SwiGLU"] == 1, "Expected one SwiGLU node.");
  ORT_RETURN_IF_NOT(op_to_count["com.microsoft.QuickGelu"] == 0, "QuickGelu should be fused.");
  ORT_RETURN_IF_NOT(op_to_count["Mul"] == 0, "Mul should be fused.");

  for (const auto& node : graph.Nodes()) {
    if (node.OpType() != "SwiGLU") continue;
    ORT_RETURN_IF_NOT(node.InputDefs().size() == 2, "SwiGLU must take gate and up.");
    ORT_RETURN_IF_NOT(node.InputDefs()[0]->Name() == gate_name, "SwiGLU input 0 must be gate.");
    ORT_RETURN_IF_NOT(node.InputDefs()[1]->Name() == up_name, "SwiGLU input 1 must be up.");
    ORT_RETURN_IF_NOT(node.GetExecutionProviderType() == kCudaExecutionProvider, "SwiGLU must stay on CUDA.");
    const auto* alpha = graph_utils::GetNodeAttribute(node, "activation_alpha");
    ORT_RETURN_IF_NOT(alpha != nullptr && alpha->f() == kAlpha, "activation_alpha must carry QuickGelu alpha.");
    const auto* round_activation = graph_utils::GetNodeAttribute(node, "round_activation");
    ORT_RETURN_IF_NOT(round_activation != nullptr && round_activation->i() == 1,
                      "round_activation must keep QuickGelu's rounding to the tensor type.");
  }
  return Status::OK();
}

Status CheckUnfused(const Graph& graph) {
  auto op_to_count = CountOpsInGraph(graph);
  ORT_RETURN_IF_NOT(op_to_count["com.microsoft.SwiGLU"] == 0, "Graph was fused unexpectedly.");
  ORT_RETURN_IF_NOT(op_to_count["com.microsoft.QuickGelu"] == 1 && op_to_count["Mul"] == 1,
                    "QuickGelu and Mul should be kept.");
  return Status::OK();
}

void RunFusionTest(const BuildOptions& opts, bool expect_fused, const logging::Logger& logger) {
  std::string gate_name;
  std::string up_name;
  auto build = [&](ModelTestBuilder& builder) { BuildQuickGeluMul(builder, opts, gate_name, up_name); };
  auto check = [&](Graph& graph) {
    return expect_fused ? CheckFused(graph, gate_name, up_name) : CheckUnfused(graph);
  };
  ASSERT_STATUS_OK(TestGraphTransformer(build, /*opset_version=*/14, logger, MakeCudaTransformer(),
                                        TransformerLevel::Level2, /*steps=*/1, nullptr, check));
}

// x * Sigmoid(x) * up, which QuickGeluFusion turns into the pattern above.
template <typename T>
void BuildDecomposedSwiGlu(ModelTestBuilder& builder) {
  const std::vector<int64_t> shape{kRows, kCols};
  NodeArg* gate = builder.MakeInput<T>(shape, T(-3.0f), T(3.0f));
  NodeArg* up = builder.MakeInput<T>(shape, T(-3.0f), T(3.0f));
  NodeArg* sigmoid = builder.MakeIntermediate<T>(shape);
  NodeArg* silu = builder.MakeIntermediate<T>(shape);
  NodeArg* output = builder.MakeOutput<T>(shape);
  builder.AddNode("Sigmoid", {gate}, {sigmoid});
  builder.AddNode("Mul", {gate, sigmoid}, {silu});
  builder.AddNode("Mul", {silu, up}, {output});
}

template <typename T>
void RunCudaParityTest(double tolerance) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA execution provider is not available";
  }

  auto check = [](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.SwiGLU"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.QuickGelu"], 0);
    EXPECT_EQ(op_to_count["Sigmoid"], 0);
    EXPECT_EQ(op_to_count["Mul"], 0);
  };

  TransformerTester(BuildDecomposedSwiGlu<T>, check, TransformerLevel::Level1, TransformerLevel::Level2,
                    /*opset_version=*/14, tolerance, 0.0, nullptr, {}, {}, std::move(cuda_ep));
}

constexpr int64_t kExactRows = 16;
constexpr int64_t kExactCols = 128;

// gate -> QuickGelu -> Mul <- up in T. QuickGelu rounds its output to T before the Mul, so the fused node has
// to as well. A subnormal or zero intermediate makes a missing rounding obvious, and a tolerance of zero holds
// the fusion to the unfused graph's exact result.
template <typename T>
void RunCudaQuickGeluMulExactParityTest(float gate_min, float gate_max, float up_min, float up_max) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) {
    GTEST_SKIP() << "CUDA execution provider is not available";
  }

  auto build = [&](ModelTestBuilder& builder) {
    const std::vector<int64_t> shape{kExactRows, kExactCols};
    NodeArg* gate = builder.MakeInput<T>(shape, T(gate_min), T(gate_max));
    NodeArg* up = builder.MakeInput<T>(shape, T(up_min), T(up_max));
    NodeArg* activated = builder.MakeIntermediate<T>(shape);
    NodeArg* output = builder.MakeOutput<T>(shape);
    Node& quick_gelu = builder.AddNode("QuickGelu", {gate}, {activated}, kMSDomain);
    quick_gelu.AddAttribute("alpha", 1.0f);
    builder.AddNode("Mul", {activated, up}, {output});
  };

  auto check = [](InferenceSessionWrapper& session) {
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.SwiGLU"], 1);
    EXPECT_EQ(op_to_count["com.microsoft.QuickGelu"], 0);
    EXPECT_EQ(op_to_count["Mul"], 0);
  };

  TransformerTester(build, check, TransformerLevel::Level1, TransformerLevel::Level2,
                    /*opset_version=*/14, /*per_sample_tolerance=*/0.0, /*relative_per_sample_tolerance=*/0.0,
                    nullptr, {}, {}, std::move(cuda_ep));
}

// A zero activation_beta must leave `up` as it is: adding +0.0 would turn a -0.0 into +0.0, while QuickGelu
// followed by Mul keeps the sign. TransformerTester compares values, and -0.0 == +0.0, so this checks the sign bit
// of every output of both graphs. Each gate is paired with up = +0.0 and -0.0, and every product is a zero.
template <typename T>
void RunCudaSignedZeroTest() {
  if (!DefaultCudaExecutionProvider()) {
    GTEST_SKIP() << "CUDA execution provider is not available";
  }

  // QuickGelu(-100) with alpha 1 takes the double-precision branch of the kernel, the others the float one.
  std::vector<T> gate_data;
  std::vector<T> up_data;
  std::vector<std::string> labels;
  std::vector<char> expect_negative;
  for (float gate : {1.0f, -1.0f, 0.0f, -0.0f, -100.0f}) {
    for (float up : {0.0f, -0.0f}) {
      gate_data.push_back(T(gate));
      up_data.push_back(T(up));
      labels.push_back("gate " + std::to_string(gate) + " up " + std::to_string(up));
      // QuickGelu keeps the sign of gate, and the Mul xors in the sign of up.
      expect_negative.push_back(std::signbit(gate) != std::signbit(up));
    }
  }
  const std::vector<int64_t> shape{1, static_cast<int64_t>(gate_data.size())};

  Model model("SignedZero", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 14}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger());
  ModelTestBuilder builder(model.MainGraph());
  NodeArg* gate = builder.MakeInput<T>(shape, gate_data);
  NodeArg* up = builder.MakeInput<T>(shape, up_data);
  NodeArg* activated = builder.MakeIntermediate<T>(shape);
  NodeArg* output = builder.MakeOutput<T>(shape);
  builder.AddNode("QuickGelu", {gate}, {activated}, kMSDomain).AddAttribute("alpha", 1.0f);
  builder.AddNode("Mul", {activated, up}, {output});
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());

  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  auto run = [&](TransformerLevel level, int expected_swiglu_nodes) {
    SessionOptions session_options;
    session_options.graph_optimization_level = level;
    InferenceSessionWrapper session{session_options, GetEnvironment()};
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    std::istringstream model_stream(model_data);
    ASSERT_STATUS_OK(session.Load(model_stream));
    ASSERT_STATUS_OK(session.Initialize());
    auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(op_to_count["com.microsoft.SwiGLU"], expected_swiglu_nodes);

    std::vector<OrtValue> fetches;
    ASSERT_STATUS_OK(session.Run(RunOptions(), builder.feeds_, builder.output_names_, &fetches));
    ASSERT_EQ(fetches.size(), 1u);
    const auto values = fetches[0].Get<Tensor>().DataAsSpan<T>();
    ASSERT_EQ(values.size(), labels.size());
    for (size_t i = 0; i < values.size(); ++i) {
      const float value = static_cast<float>(values[i]);
      EXPECT_EQ(value, 0.0f) << labels[i];
      EXPECT_EQ(std::signbit(value), expect_negative[i] != 0) << labels[i];
    }
  };

  ASSERT_NO_FATAL_FAILURE(run(TransformerLevel::Level1, /*expected_swiglu_nodes=*/0));
  ASSERT_NO_FATAL_FAILURE(run(TransformerLevel::Level2, /*expected_swiglu_nodes=*/1));
}

}  // namespace

TEST_F(GraphTransformationTests, SwiGluFusionFusesQuickGeluMul) {
  RunFusionTest(BuildOptions{}, /*expect_fused=*/true, *logger_);
}

TEST_F(GraphTransformationTests, SwiGluFusionFusesWhenUpIsFirstMulInput) {
  BuildOptions opts;
  opts.up_first = true;
  RunFusionTest(opts, /*expect_fused=*/true, *logger_);
}

TEST_F(GraphTransformationTests, SwiGluFusionPreservesProducedUpEdge) {
  std::string gate_name;
  std::string up_name;
  NodeIndex producer_index = 0;
  auto build = [&](ModelTestBuilder& builder) {
    const std::vector<int64_t> shape{kRows, kCols};
    NodeArg* gate = builder.MakeInput<float>(shape, -3.0f, 3.0f);
    NodeArg* raw_up = builder.MakeInput<float>(shape, -3.0f, 3.0f);
    NodeArg* up = builder.MakeIntermediate<float>(shape);
    NodeArg* activated = builder.MakeIntermediate<float>(shape);
    Node& producer = builder.AddNode("Identity", {raw_up}, {up});
    producer_index = producer.Index();
    Node& quick_gelu = builder.AddNode("QuickGelu", {gate}, {activated}, kMSDomain);
    quick_gelu.AddAttribute("alpha", kAlpha);
    builder.AddNode("Mul", {activated, up}, {builder.MakeOutput<float>(shape)});
    gate_name = gate->Name();
    up_name = up->Name();
    for (auto& node : builder.graph_.Nodes()) {
      node.SetExecutionProviderType(kCudaExecutionProvider);
    }
  };
  auto before = [&](Graph& graph) {
    for (const auto& node : graph.Nodes()) {
      if (node.OpType() != "Mul") continue;
      const auto* edge = graph_utils::GetInputEdge(node, 1);
      ORT_RETURN_IF_NOT(edge != nullptr && edge->GetNode().Index() == producer_index,
                        "The up producer edge must exist before fusion.");
      return Status::OK();
    }
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Expected a Mul node.");
  };
  auto after = [&](Graph& graph) {
    ORT_RETURN_IF_ERROR(CheckFused(graph, gate_name, up_name));
    const Node* producer = graph.GetNode(producer_index);
    ORT_RETURN_IF_NOT(producer != nullptr && producer->OpType() == "Identity",
                      "The up producer must not be eliminated.");
    for (const auto& node : graph.Nodes()) {
      if (node.OpType() != "SwiGLU") continue;
      const auto* edge = graph_utils::GetInputEdge(node, 1);
      ORT_RETURN_IF_NOT(edge != nullptr && edge->GetNode().Index() == producer_index &&
                            edge->GetSrcArgIndex() == 0 && edge->GetDstArgIndex() == 1,
                        "The producer must stay connected to SwiGLU input 1.");
    }
    return Status::OK();
  };
  Model model("ProducedUp", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
              {{kOnnxDomain, 14}, {kMSDomain, 1}}, {}, *logger_);
  Graph& graph = model.MainGraph();
  ModelTestBuilder builder(graph);
  build(builder);
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(graph.Resolve());
  ASSERT_STATUS_OK(before(graph));
  bool modified = false;
  // Check explicit rewiring before Resolve can rebuild edges; do not run Identity elimination.
  ASSERT_STATUS_OK(MakeCudaTransformer()->ApplyImpl(graph, modified, 0, *logger_));
  ASSERT_TRUE(modified);
  ASSERT_STATUS_OK(after(graph));
  ASSERT_STATUS_OK(graph.Resolve());
  ASSERT_STATUS_OK(after(graph));
}

TEST_F(GraphTransformationTests, SwiGluFusionSkipsBroadcastMul) {
  BuildOptions opts;
  opts.broadcast_up = true;
  RunFusionTest(opts, /*expect_fused=*/false, *logger_);
}

TEST_F(GraphTransformationTests, SwiGluFusionSkipsSharedQuickGeluOutput) {
  BuildOptions opts;
  opts.extra_gelu_consumer = true;
  RunFusionTest(opts, /*expect_fused=*/false, *logger_);
}

TEST_F(GraphTransformationTests, SwiGluFusionSkipsCpuAssignedNodes) {
  BuildOptions opts;
  opts.ep = kCpuExecutionProvider;
  RunFusionTest(opts, /*expect_fused=*/false, *logger_);
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaFloatParity) {
  RunCudaParityTest<float>(1e-5);
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaFloat16Parity) {
  RunCudaParityTest<MLFloat16>(5e-3);
}

// The next tests compare the fused node bit for bit with QuickGelu followed by Mul.
TEST_F(GraphTransformationTests, SwiGluFusionCudaFloatExactAfterQuickGeluRounding) {
  // alpha * gate crosses -87, where QuickGelu switches to double and narrows the result to float.
  RunCudaQuickGeluMulExactParityTest<float>(-110.0f, -60.0f, 1e20f, 1e30f);
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaFloat16ExactAfterQuickGeluRounding) {
  RunCudaQuickGeluMulExactParityTest<MLFloat16>(-12.0f, 6.0f, -8.0f, 8.0f);
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaFloat16NegativeTailExact) {
  // QuickGelu lands in the fp16 subnormal range or on zero, and a large up scales the rounding error back up.
  RunCudaQuickGeluMulExactParityTest<MLFloat16>(-32.0f, -16.0f, 30000.0f, 65504.0f);
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaBFloat16ExactAfterQuickGeluRounding) {
  RunCudaQuickGeluMulExactParityTest<BFloat16>(-12.0f, 6.0f, -8.0f, 8.0f);
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaBFloat16NegativeTailExact) {
  // QuickGelu's bf16 output falls to subnormals and then to zero near -97, which an unrounded product with a
  // large up would hide.
  RunCudaQuickGeluMulExactParityTest<BFloat16>(-110.0f, -60.0f, 1e37f, 1e38f);
}

// The fusion's zero activation_beta must not change the sign of a zero product, which a reciprocal turns into -inf
// or +inf downstream.
TEST_F(GraphTransformationTests, SwiGluFusionCudaFloatKeepsSignOfZero) {
  RunCudaSignedZeroTest<float>();
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaFloat16KeepsSignOfZero) {
  RunCudaSignedZeroTest<MLFloat16>();
}

TEST_F(GraphTransformationTests, SwiGluFusionCudaBFloat16KeepsSignOfZero) {
  RunCudaSignedZeroTest<BFloat16>();
}

namespace {

constexpr int64_t kProjectionK = 64;
constexpr int64_t kProjectionN = 8;

struct ProjectionOptions {
  bool up_first = false;
  bool dynamic_shape = false;
  bool typed_data = false;
  bool decomposed = false;
  const char* ep = kCudaExecutionProvider;
};

struct ProjectionNodes {
  Node* gate;
  Node* up;
  Node* swiglu;
  Node* source;
};

std::vector<uint8_t> ProjectionWeights(bool gate) {
  std::vector<uint8_t> values(kProjectionN * (kProjectionK / 32) * 16);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<uint8_t>((i * (gate ? 7 : 11) + (gate ? 19 : 31)) % 256);
  }
  return values;
}

std::vector<MLFloat16> ProjectionScales(bool gate) {
  std::vector<MLFloat16> values(kProjectionN * (kProjectionK / 32));
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = MLFloat16(0.0125f * static_cast<float>(i + (gate ? 1 : 2)));
  }
  return values;
}

ProjectionNodes BuildProjections(ModelTestBuilder& builder, const ProjectionOptions& opts) {
  const std::vector<int64_t> shape{1, 2, kProjectionK};
  NodeArg* input = opts.dynamic_shape
                       ? builder.MakeInput<MLFloat16>(std::optional<std::vector<int64_t>>{{-1, -1, kProjectionK}})
                       : builder.MakeInput<MLFloat16>(shape, MLFloat16(-0.5f), MLFloat16(0.5f));
  NodeArg* x = builder.MakeIntermediate<MLFloat16>(opts.dynamic_shape ? std::vector<int64_t>{-1, -1, kProjectionK}
                                                                      : shape);
  Node& source = builder.AddNode("Identity", {input}, {x});
  const auto add_projection = [&](bool gate) -> Node* {
    auto weights = ProjectionWeights(gate);
    auto scales = ProjectionScales(gate);
    NodeArg* b = nullptr;
    NodeArg* s = nullptr;
    if (opts.typed_data) {
      ONNX_NAMESPACE::TensorProto weight;
      weight.set_name(builder.graph_.GenerateNodeArgName("typed_weight"));
      weight.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
      for (int64_t dim : {kProjectionN, kProjectionK / 32, int64_t{16}}) weight.add_dims(dim);
      for (uint8_t value : weights) weight.add_int32_data(value);
      b = &graph_utils::AddInitializer(builder.graph_, weight);
      ONNX_NAMESPACE::TensorProto scale;
      scale.set_name(builder.graph_.GenerateNodeArgName("typed_scale"));
      scale.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
      scale.add_dims(static_cast<int64_t>(scales.size()));
      for (MLFloat16 value : scales) scale.add_int32_data(value.val);
      s = &graph_utils::AddInitializer(builder.graph_, scale);
    } else {
      b = builder.MakeInitializer<uint8_t>({kProjectionN, kProjectionK / 32, 16}, weights);
      s = builder.MakeInitializer<MLFloat16>({kProjectionN * (kProjectionK / 32)}, scales);
    }
    NodeArg* output = builder.MakeIntermediate<MLFloat16>(
        opts.dynamic_shape ? std::vector<int64_t>{-1, -1, kProjectionN} : std::vector<int64_t>{1, 2, kProjectionN});
    Node& node = builder.AddNode("MatMulNBits", {x, b, s}, {output}, kMSDomain);
    node.AddAttribute("K", kProjectionK);
    node.AddAttribute("N", kProjectionN);
    node.AddAttribute("bits", int64_t{4});
    node.AddAttribute("block_size", int64_t{32});
    return &node;
  };
  Node* gate = nullptr;
  Node* up = nullptr;
  if (opts.up_first) {
    up = add_projection(false);
    gate = add_projection(true);
  } else {
    gate = add_projection(true);
    up = add_projection(false);
  }
  NodeArg* output = builder.MakeOutput<MLFloat16>(std::nullopt);
  Node* swiglu = nullptr;
  if (opts.decomposed) {
    NodeArg* sigmoid = builder.MakeIntermediate<MLFloat16>(std::nullopt);
    NodeArg* silu = builder.MakeIntermediate<MLFloat16>(std::nullopt);
    builder.AddNode("Sigmoid", {gate->MutableOutputDefs()[0]}, {sigmoid});
    builder.AddNode("Mul", {gate->MutableOutputDefs()[0], sigmoid}, {silu});
    builder.AddNode("Mul", {silu, up->MutableOutputDefs()[0]}, {output});
  } else {
    swiglu = &builder.AddNode("SwiGLU", {gate->MutableOutputDefs()[0], up->MutableOutputDefs()[0]},
                              {output}, kMSDomain);
    swiglu->AddAttribute("activation_alpha", 1.25f);
    swiglu->AddAttribute("activation_beta", 0.125f);
    swiglu->AddAttribute("limit", 3.0f);
    swiglu->AddAttribute("round_activation", int64_t{1});
  }
  for (auto& node : builder.graph_.Nodes()) node.SetExecutionProviderType(opts.ep);
  return {gate, up, swiglu, &source};
}

void CheckProjectionPacking(const Graph& graph, bool expect_packed, bool check_bytes = true) {
  auto counts = CountOpsInGraph(graph);
  ASSERT_EQ(counts["com.microsoft.MatMulNBits"], expect_packed ? 1 : 2);
  ASSERT_EQ(counts["com.microsoft.SwiGLU"], 1);
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == "SwiGLU") {
      EXPECT_EQ(node.InputDefs().size(), expect_packed ? 1u : 2u);
    }
    if (!expect_packed || node.OpType() != "MatMulNBits") continue;
    EXPECT_EQ(graph_utils::GetNodeAttribute(node, "N")->i(), 2 * kProjectionN);
    EXPECT_EQ(node.GetExecutionProviderType(), kCudaExecutionProvider);
    if (!check_bytes) continue;
    auto weights = ProjectionWeights(true);
    auto up_weights = ProjectionWeights(false);
    weights.insert(weights.end(), up_weights.begin(), up_weights.end());
    auto scales = ProjectionScales(true);
    auto up_scales = ProjectionScales(false);
    scales.insert(scales.end(), up_scales.begin(), up_scales.end());
    const auto* b = graph.GetConstantInitializer(node.InputDefs()[1]->Name(), true);
    const auto* s = graph.GetConstantInitializer(node.InputDefs()[2]->Name(), true);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(s, nullptr);
    Initializer packed_b(graph, *b, graph.ModelPath(), true);
    Initializer packed_s(graph, *s, graph.ModelPath(), true);
    auto actual_b = packed_b.DataAsSpan<uint8_t>();
    auto actual_s = packed_s.DataAsSpan<MLFloat16>();
    ASSERT_EQ(actual_b.size(), weights.size());
    ASSERT_EQ(actual_s.size(), scales.size());
    for (size_t i = 0; i < weights.size(); ++i) EXPECT_EQ(actual_b[i], weights[i]);
    for (size_t i = 0; i < scales.size(); ++i) EXPECT_EQ(actual_s[i].val, scales[i].val);
  }
}

}  // namespace

TEST_F(GraphTransformationTests, SwiGluProjectionFusionPacksRawAndTypedWithDynamicLeadingDims) {
  for (bool typed : {false, true}) {
    for (bool up_first : {false, true}) {
      Model model("ProjectionPacking", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
                  {{kOnnxDomain, 14}, {kMSDomain, 1}}, {}, *logger_);
      Graph& graph = model.MainGraph();
      ModelTestBuilder builder(graph);
      ProjectionOptions opts;
      opts.typed_data = typed;
      opts.up_first = up_first;
      opts.dynamic_shape = true;
      auto nodes = BuildProjections(builder, opts);
      const auto source_index = nodes.source->Index();
      const auto output_name = nodes.swiglu->OutputDefs()[0]->Name();
      // A shared initializer must survive even though its original projection is removed.
      const auto weight_name = nodes.gate->InputDefs()[1]->Name();
      auto* weight_arg = nodes.gate->MutableInputDefs()[1];
      builder.AddNode("Identity", {weight_arg}, {builder.MakeOutput<uint8_t>(std::nullopt)});
      builder.SetGraphOutputs();
      ASSERT_STATUS_OK(graph.Resolve());
      const auto original_attributes = nodes.swiglu->GetAttributes();
      bool modified = false;
      SwiGluProjectionFusion transformer;
      ASSERT_STATUS_OK(transformer.ApplyImpl(graph, modified, 0, *logger_));
      ASSERT_TRUE(modified);
      CheckProjectionPacking(graph, true);
      for (const auto& node : graph.Nodes()) {
        if (node.OpType() == "MatMulNBits") {
          const auto* edge = graph_utils::GetInputEdge(node, 0);
          ASSERT_NE(edge, nullptr);
          EXPECT_EQ(edge->GetNode().Index(), source_index);
        } else if (node.OpType() == "SwiGLU") {
          EXPECT_EQ(node.OutputDefs()[0]->Name(), output_name);
          ASSERT_EQ(node.GetAttributes().size(), original_attributes.size());
          for (const auto& [name, value] : original_attributes) {
            EXPECT_EQ(node.GetAttributes().at(name).SerializeAsString(), value.SerializeAsString());
          }
          EXPECT_EQ(node.GetExecutionProviderType(), kCudaExecutionProvider);
          ASSERT_NE(graph_utils::GetInputEdge(node, 0), nullptr);
        }
      }
      ASSERT_STATUS_OK(graph.Resolve());
      EXPECT_NE(graph.GetConstantInitializer(weight_name, true), nullptr);
      CheckProjectionPacking(graph, true);
    }
  }
}

TEST_F(GraphTransformationTests, SwiGluProjectionFusionRejectsUnsafeTopologyTypesAndLayouts) {
  const std::vector<std::string> cases{
      "cpu", "other_x", "shared_output", "graph_output", "nonconstant", "overridable", "accuracy",
      "bits", "block_size", "K", "N", "prepacked", "weight_layout", "scale_layout", "type", "optional_input",
      "float", "bfloat16", "k_tail", "n_overflow", "size_overflow"};
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case);
    Model model("RejectProjection", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
                {{kOnnxDomain, 14}, {kMSDomain, 1}}, {}, *logger_);
    Graph& graph = model.MainGraph();
    ModelTestBuilder builder(graph);
    ProjectionOptions opts;
    if (test_case == "cpu") opts.ep = kCpuExecutionProvider;
    auto nodes = BuildProjections(builder, opts);
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(graph.Resolve());
    // Mutate after Resolve: some negative cases deliberately have inconsistent operator metadata.
    if (test_case == "other_x") {
      nodes.up->MutableInputDefs()[0] = builder.MakeInput<MLFloat16>(
          std::optional<std::vector<int64_t>>{{1, 2, kProjectionK}});
    } else if (test_case == "shared_output") {
      builder.AddNode("Identity", {nodes.gate->MutableOutputDefs()[0]},
                      {builder.MakeOutput<MLFloat16>(std::nullopt)});
      builder.SetGraphOutputs();
      ASSERT_STATUS_OK(graph.Resolve());
    } else if (test_case == "graph_output") {
      auto outputs = graph.GetOutputs();
      outputs.push_back(nodes.gate->MutableOutputDefs()[0]);
      graph.SetOutputs(outputs);
    } else if (test_case == "nonconstant") {
      nodes.up->MutableInputDefs()[1] = builder.MakeInput<uint8_t>(
          std::optional<std::vector<int64_t>>{{kProjectionN, kProjectionK / 32, 16}});
    } else if (test_case == "overridable") {
      auto inputs = graph.GetInputsIncludingInitializers();
      inputs.push_back(nodes.gate->MutableInputDefs()[1]);
      graph.SetInputs(inputs);
      ASSERT_STATUS_OK(graph.Resolve());
    } else if (test_case == "accuracy") {
      nodes.up->AddAttribute("accuracy_level", int64_t{1});
    } else if (test_case == "bits" || test_case == "block_size" || test_case == "K" || test_case == "N") {
      nodes.up->AddAttribute(test_case, int64_t{16});
    } else if (test_case == "prepacked") {
      nodes.up->AddAttribute("weight_prepacked", int64_t{1});
    } else if (test_case == "weight_layout") {
      nodes.up->MutableInputDefs()[1] = builder.MakeInitializer<uint8_t>({kProjectionN * 32},
                                                                         std::vector<uint8_t>(kProjectionN * 32));
    } else if (test_case == "scale_layout") {
      nodes.up->MutableInputDefs()[2] = builder.MakeInitializer<MLFloat16>(
          {kProjectionN, kProjectionK / 32}, ProjectionScales(false));
    } else if (test_case == "type") {
      nodes.up->MutableInputDefs()[2] = builder.MakeInitializer<float>(
          {kProjectionN * (kProjectionK / 32)}, std::vector<float>(kProjectionN * (kProjectionK / 32), 1.0f));
    } else if (test_case == "optional_input") {
      nodes.up->MutableInputDefs().push_back(builder.MakeInitializer<uint8_t>({1}, {uint8_t{8}}));
    } else if (test_case == "float" || test_case == "bfloat16") {
      auto* other = test_case == "float"
                        ? builder.MakeInput<float>(std::optional<std::vector<int64_t>>{{1, 2, kProjectionK}})
                        : builder.MakeInput<BFloat16>(std::optional<std::vector<int64_t>>{{1, 2, kProjectionK}});
      nodes.gate->MutableInputDefs()[0] = other;
      nodes.up->MutableInputDefs()[0] = other;
    } else if (test_case == "k_tail") {
      nodes.gate->AddAttribute("K", kProjectionK + 1);
      nodes.up->AddAttribute("K", kProjectionK + 1);
    } else if (test_case == "n_overflow") {
      nodes.gate->AddAttribute("N", std::numeric_limits<int64_t>::max());
    } else if (test_case == "size_overflow") {
      nodes.gate->AddAttribute("K", std::numeric_limits<int64_t>::max() / 32 * 32);
    }
    bool modified = false;
    ASSERT_STATUS_OK(SwiGluProjectionFusion().ApplyImpl(graph, modified, 0, *logger_));
    EXPECT_FALSE(modified);
    CheckProjectionPacking(graph, false);
  }
}

TEST_F(GraphTransformationTests, SwiGluProjectionFusionOptInAndRegistrationOrder) {
  for (const auto& [enable, exclude] : {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}}) {
    Model model("RegisteredProjectionPacking", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 14}, {kMSDomain, 1}}, {}, *logger_);
    Graph& graph = model.MainGraph();
    ModelTestBuilder builder(graph);
    ProjectionOptions opts;
    opts.decomposed = true;
    BuildProjections(builder, opts);
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(graph.Resolve());
    // ConstantFolding retains a reference to session_options.config_options.
    SessionOptions session_options;
    if (enable) {
      ASSERT_STATUS_OK(
          session_options.config_options.AddConfigEntry(kOrtSessionOptionsCudaEnableSwiGluProjectionFusion, "1"));
    }
    auto cpu_ep = DefaultCpuExecutionProvider();
    InlinedHashSet<std::string> disable_list;
    if (exclude) disable_list.insert("SwiGluProjectionFusion");
    for (auto level : {TransformerLevel::Level1, TransformerLevel::Level2}) {
      bool activation_seen = false;
      for (auto& transformer : optimizer_utils::GenerateTransformers(level, session_options, *cpu_ep, *logger_,
                                                                     disable_list)) {
        if (transformer->Name() == "SwiGluFusion") activation_seen = true;
        if (transformer->Name() == "SwiGluProjectionFusion") EXPECT_TRUE(activation_seen);
        bool modified = false;
        ASSERT_STATUS_OK(transformer->Apply(graph, modified, *logger_));
      }
    }
    CheckProjectionPacking(graph, enable && !exclude);
    auto counts = CountOpsInGraph(graph);
    EXPECT_EQ(counts["Mul"], 0);
    EXPECT_EQ(counts["Sigmoid"], 0);
  }
}

#if !defined(__wasm__)
TEST_F(GraphTransformationTests, SwiGluProjectionFusionLoadsFileSlicesAndGraphOwnedExternalMemory) {
  // Fixtures live in the test working directory, never the system temporary directory.
  struct FixtureFiles {
    const std::filesystem::path model_path = std::filesystem::absolute(
        "swiglu_projection_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".onnx");
    const std::filesystem::path data_path = std::filesystem::path(model_path).replace_extension(".bin");
    ~FixtureFiles() {
      std::error_code error;
      std::filesystem::remove(model_path, error);
      std::filesystem::remove(data_path, error);
    }
  } files;
  Model model("ExternalProjectionPacking", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), {{kOnnxDomain, 14}, {kMSDomain, 1}}, {}, *logger_);
  ModelTestBuilder builder(model.MainGraph());
  BuildProjections(builder, ProjectionOptions{});
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());
  ASSERT_STATUS_OK(Model::SaveWithExternalInitializers(model, files.model_path, files.data_path.filename(),
                                                       ModelSavingOptions{/*initializer_size_threshold=*/0}));
  for (bool in_memory : {false, true}) {
    std::shared_ptr<Model> loaded;
    ASSERT_STATUS_OK(Model::Load(files.model_path.native(), loaded, nullptr, *logger_));
    Graph& graph = loaded->MainGraph();
    EXPECT_EQ(graph.ModelPath(), files.model_path);
    InlinedVector<std::string> constants;
    for (auto& node : graph.Nodes()) {
      node.SetExecutionProviderType(kCudaExecutionProvider);
      if (node.OpType() == "MatMulNBits") {
        for (size_t i : {size_t{1}, size_t{2}}) {
          constants.push_back(node.InputDefs()[i]->Name());
          const auto* proto = graph.GetConstantInitializer(constants.back(), true);
          ASSERT_NE(proto, nullptr);
          EXPECT_TRUE(utils::HasExternalDataInFile(*proto));
        }
      }
    }
    ASSERT_EQ(constants.size(), 4u);
    if (in_memory) {
      for (const auto& name : constants) {
        const auto* proto = graph.GetConstantInitializer(name, true);
        Initializer data(graph, *proto, graph.ModelPath());
        ONNX_NAMESPACE::TensorProto replacement;
        OrtValue value;
        data.ToProtoWithOrtValue(replacement, value);
        if (replacement.data_type() == ONNX_NAMESPACE::TensorProto_DataType_UINT8) {
          ASSERT_TRUE(utils::HasExternalDataInMemory(replacement));
        }
        graph.RemoveInitializedTensor(name);
        ASSERT_STATUS_OK(graph.AddInitializedOrtValue(replacement, value));
      }
      // B's backing OrtValue must remain readable even after the original disk blob disappears.
      ASSERT_TRUE(std::filesystem::remove(files.data_path));
    }
    bool modified = false;
    ASSERT_STATUS_OK(SwiGluProjectionFusion().ApplyImpl(graph, modified, 0, *logger_));
    ASSERT_TRUE(modified);
    CheckProjectionPacking(graph, true);
    ASSERT_STATUS_OK(graph.Resolve());
    CheckProjectionPacking(graph, true);
  }
}
#endif

TEST_F(GraphTransformationTests, SwiGluProjectionFusionCudaFloat16PipelineParity) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (!cuda_ep) GTEST_SKIP() << "CUDA execution provider is not available";
  auto build = [](ModelTestBuilder& builder) {
    ProjectionOptions opts;
    opts.decomposed = true;
    BuildProjections(builder, opts);
  };
  auto check = [](InferenceSessionWrapper& session) {
    // FinalizeSessionState may release graph initializer records after CUDA PrePack.
    CheckProjectionPacking(session.GetGraph(), true, false);
    for (const auto& node : session.GetGraph().Nodes()) {
      if (node.OpType() == "MatMulNBits" || node.OpType() == "SwiGLU") {
        EXPECT_EQ(node.GetExecutionProviderType(), kCudaExecutionProvider);
      }
    }
  };
  TransformerTester(build, check, TransformerLevel::Level1, TransformerLevel::Level2, 14, /*per_sample_tolerance=*/0.002, /*relative_per_sample_tolerance=*/0.001, nullptr, [](SessionOptions& options) { ASSERT_STATUS_OK(options.config_options.AddConfigEntry(
                                                                                                                                                                                                              kOrtSessionOptionsCudaEnableSwiGluProjectionFusion, "1")); }, {}, std::move(cuda_ep));
}

#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
