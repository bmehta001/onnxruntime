// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/swiglu_fusion.h"

#include <array>
#include <limits>

#include "core/common/safeint.h"
#include "core/framework/tensorprotoutils.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {

namespace {

// QuickGelu's schema default; QuickGeluFusion always writes the attribute explicitly.
constexpr float kQuickGeluDefaultAlpha = 1.702f;

// Mul broadcasts but SwiGLU does not, so both operands must provably share one shape.
bool HaveSameShape(const NodeArg& a, const NodeArg& b) {
  const auto* shape_a = a.Shape();
  const auto* shape_b = b.Shape();
  if (shape_a == nullptr || shape_b == nullptr || shape_a->dim_size() == 0 ||
      shape_a->dim_size() != shape_b->dim_size()) {
    return false;
  }

  for (int i = 0; i < shape_a->dim_size(); ++i) {
    const auto& dim_a = shape_a->dim(i);
    const auto& dim_b = shape_b->dim(i);
    if (utils::HasDimValue(dim_a) && utils::HasDimValue(dim_b)) {
      if (dim_a.dim_value() != dim_b.dim_value()) return false;
    } else if (utils::HasDimParam(dim_a) && utils::HasDimParam(dim_b)) {
      if (dim_a.dim_param() != dim_b.dim_param()) return false;
    } else {
      return false;
    }
  }
  return true;
}

bool IsSupportedType(const NodeArg& arg) {
  const auto* type = arg.Type();
  return type != nullptr &&
         (*type == "tensor(float)" || *type == "tensor(float16)" || *type == "tensor(bfloat16)");
}

}  // namespace

Status SwiGluFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();
  for (auto node_index : node_topology_list) {
    auto* p_node = graph.GetNode(node_index);
    if (p_node == nullptr) continue;

    Node& mul_node = *p_node;
    ORT_RETURN_IF_ERROR(Recurse(mul_node, modified, graph_level, logger));

    if (!graph_utils::IsSupportedOptypeVersionAndDomain(mul_node, "Mul", {7, 13, 14}) ||
        !graph_utils::IsSupportedProvider(mul_node, GetCompatibleExecutionProviders())) {
      continue;
    }

    int gate_index = -1;
    for (int i = 0; i < 2; ++i) {
      const Node* input_node = graph_utils::GetInputNode(mul_node, i);
      if (input_node != nullptr &&
          graph_utils::IsSupportedOptypeVersionAndDomain(*input_node, "QuickGelu", {1}, kMSDomain) &&
          input_node->GetExecutionProviderType() == mul_node.GetExecutionProviderType() &&
          optimizer_utils::CheckOutputEdges(graph, *input_node, 1)) {
        gate_index = i;
        break;
      }
    }
    if (gate_index < 0) continue;

    const int up_index = 1 - gate_index;
    Node& quick_gelu_node = *graph.GetNode(graph_utils::GetInputNode(mul_node, gate_index)->Index());
    NodeArg* gate_arg = quick_gelu_node.MutableInputDefs()[0];
    NodeArg* up_arg = mul_node.MutableInputDefs()[up_index];
    if (!IsSupportedType(*gate_arg) || !HaveSameShape(*gate_arg, *up_arg)) continue;

    const auto* alpha_attr = graph_utils::GetNodeAttribute(quick_gelu_node, "alpha");
    const float alpha = alpha_attr != nullptr ? alpha_attr->f() : kQuickGeluDefaultAlpha;

    // FinalizeNodeFusion only moves input edges of the first fused node, so `up` is re-wired below.
    const Node::EdgeEnd* up_edge = graph_utils::GetInputEdge(mul_node, up_index);
    const NodeIndex up_src_node = up_edge != nullptr ? up_edge->GetNode().Index() : 0;
    const int up_src_arg_index = up_edge != nullptr ? up_edge->GetSrcArgIndex() : -1;

    Node& swiglu_node = graph.AddNode(graph.GenerateNodeName(mul_node.Name() + "/SwiGluFusion/"), "SwiGLU",
                                      "fused QuickGelu and Mul", std::array{gate_arg, up_arg},
                                      std::array{mul_node.MutableOutputDefs()[0]}, nullptr, kMSDomain);
    swiglu_node.AddAttribute("activation_alpha", alpha);
    // QuickGelu rounds to T before the Mul; keep that rounding so the fusion does not change results.
    swiglu_node.AddAttribute("round_activation", static_cast<int64_t>(1));
    swiglu_node.SetExecutionProviderType(mul_node.GetExecutionProviderType());

    graph_utils::FinalizeNodeFusion(graph, {quick_gelu_node, mul_node}, swiglu_node);
    if (up_src_arg_index >= 0) {
      graph.AddEdge(up_src_node, swiglu_node.Index(), up_src_arg_index, 1);
    }
    modified = true;
  }

  return Status::OK();
}

namespace {

int64_t ProjectionAttribute(const Node& node, const char* name, int64_t default_value) {
  const auto* attribute = graph_utils::GetNodeAttribute(node, name);
  return attribute == nullptr ? default_value : attribute->i();
}

bool IsHalf(const NodeArg& arg) {
  return arg.Type() != nullptr && *arg.Type() == "tensor(float16)";
}

bool HasCpuConstantBacking(const Graph& graph, const ONNX_NAMESPACE::TensorProto& proto) {
  if (!utils::HasExternalDataInMemory(proto)) return true;
  OrtValue value;
  return graph.GetOrtValueInitializer(proto.name(), value, true) && value.IsTensor() &&
         value.Get<Tensor>().Location().device.Type() == OrtDevice::CPU;
}

bool IsCanonicalProjection(const Graph& graph, const Node& node, int64_t k, int64_t n,
                           const ONNX_NAMESPACE::TensorProto*& weight,
                           const ONNX_NAMESPACE::TensorProto*& scale) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(node, "MatMulNBits", {1}, kMSDomain) ||
      node.GetExecutionProviderType() != kCudaExecutionProvider ||
      node.InputDefs().size() != 3 || node.OutputDefs().size() != 1 ||
      !optimizer_utils::CheckOutputEdges(graph, node, 1) ||
      !IsHalf(*node.InputDefs()[0]) || !IsHalf(*node.InputDefs()[2]) || !IsHalf(*node.OutputDefs()[0]) ||
      ProjectionAttribute(node, "K", 0) != k || ProjectionAttribute(node, "N", 0) != n ||
      ProjectionAttribute(node, "bits", 0) != 4 || ProjectionAttribute(node, "block_size", 0) != 32 ||
      ProjectionAttribute(node, "accuracy_level", 0) != 0 ||
      ProjectionAttribute(node, "weight_prepacked", 0) != 0) {
    return false;
  }

  // Do not silently discard an unrecognized per-projection semantic attribute.
  for (const auto& [name, attribute] : node.GetAttributes()) {
    if (name != "K" && name != "N" && name != "bits" && name != "block_size" &&
        name != "accuracy_level" && name != "weight_prepacked") {
      return false;
    }
    if (attribute.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INT) return false;
  }

  // This excludes overridable graph-input initializers, not merely non-initializer inputs.
  weight = graph.GetConstantInitializer(node.InputDefs()[1]->Name(), true);
  scale = graph.GetConstantInitializer(node.InputDefs()[2]->Name(), true);
  const int64_t blocks = k / 32;
  return weight != nullptr && scale != nullptr &&
         weight->data_type() == ONNX_NAMESPACE::TensorProto_DataType_UINT8 &&
         weight->dims_size() == 3 && weight->dims(0) == n &&
         weight->dims(1) == blocks && weight->dims(2) == 16 &&
         scale->data_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 &&
         scale->dims_size() == 1 && scale->dims(0) == n * blocks &&
         HasCpuConstantBacking(graph, *weight) && HasCpuConstantBacking(graph, *scale);
}

NodeArg& PackProjectionRows(Graph& graph, const ONNX_NAMESPACE::TensorProto& gate,
                            const ONNX_NAMESPACE::TensorProto& up, gsl::span<const int64_t> dims,
                            size_t source_bytes) {
  // The graph-aware reader covers raw/typed data, file-backed external data relative to ModelPath,
  // and Graph-owned external-in-memory OrtValues. Never interpret TensorProto::raw_data alone.
  Initializer gate_data(graph, gate, graph.ModelPath(), true);
  Initializer up_data(graph, up, graph.ModelPath(), true);
  ORT_ENFORCE(gate_data.DataAsByteSpan().size() == source_bytes &&
              up_data.DataAsByteSpan().size() == source_bytes);
  Initializer packed(static_cast<ONNX_NAMESPACE::TensorProto_DataType>(gate.data_type()),
                     graph.GenerateNodeArgName("SwiGluProjectionFusion/packed"), dims);
  auto destination = packed.MutableDataAsByteSpan();
  ORT_ENFORCE(destination.size() == SafeInt<size_t>(source_bytes) * 2);
  // Both canonical B and flat scales are output-N-major: append gate rows, then up rows.
  std::copy(gate_data.DataAsByteSpan().begin(), gate_data.DataAsByteSpan().end(), destination.begin());
  std::copy(up_data.DataAsByteSpan().begin(), up_data.DataAsByteSpan().end(),
            destination.begin() + source_bytes);
  ONNX_NAMESPACE::TensorProto proto;
  OrtValue value;
  packed.ToProtoWithOrtValue(proto, value);
  return graph_utils::AddInitializerWithOrtValue(graph, proto, std::move(value));
}

}  // namespace

Status SwiGluProjectionFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                         const logging::Logger& logger) const {
  GraphViewer viewer(graph);
  for (auto index : viewer.GetNodesInTopologicalOrder()) {
    Node* swiglu = graph.GetNode(index);
    if (swiglu == nullptr) continue;
    ORT_RETURN_IF_ERROR(Recurse(*swiglu, modified, graph_level, logger));
    if (!graph_utils::IsSupportedOptypeVersionAndDomain(*swiglu, "SwiGLU", {1}, kMSDomain) ||
        swiglu->GetExecutionProviderType() != kCudaExecutionProvider ||
        !graph_utils::IsSupportedProvider(*swiglu, GetCompatibleExecutionProviders()) ||
        swiglu->InputDefs().size() != 2 || swiglu->OutputDefs().size() != 1 ||
        !IsHalf(*swiglu->OutputDefs()[0])) {
      continue;
    }

    const Node* gate = graph_utils::GetInputNode(*swiglu, 0);
    const Node* up = graph_utils::GetInputNode(*swiglu, 1);
    if (gate == nullptr || up == nullptr || gate == up ||
        gate->InputDefs().empty() || up->InputDefs().empty() ||
        gate->InputDefs()[0] != up->InputDefs()[0]) {
      continue;
    }
    const int64_t k = ProjectionAttribute(*gate, "K", 0);
    const int64_t n = ProjectionAttribute(*gate, "N", 0);
    if (k <= 0 || n <= 0 || k % 32 != 0 || n > std::numeric_limits<int64_t>::max() / 2) continue;
    // Existing CUDA MatMulNBits dispatch narrows K and N to int.
    if (k > std::numeric_limits<int>::max() || n > std::numeric_limits<int>::max() / 2) continue;
    const int64_t blocks = k / 32;
    // Bound packed B's element count in signed shape arithmetic AND byte-addressable size_t.
    if (blocks > std::numeric_limits<int64_t>::max() / 32 / n ||
        static_cast<uint64_t>(blocks) > std::numeric_limits<size_t>::max() / 32 / static_cast<uint64_t>(n)) {
      continue;
    }
    const auto* shape = gate->InputDefs()[0]->Shape();
    if (shape == nullptr || shape->dim_size() < 2 ||
        !utils::HasDimValue(shape->dim(shape->dim_size() - 1)) ||
        shape->dim(shape->dim_size() - 1).dim_value() != k) {
      continue;
    }

    const ONNX_NAMESPACE::TensorProto *gate_weight, *gate_scale, *up_weight, *up_scale;
    if (!IsCanonicalProjection(graph, *gate, k, n, gate_weight, gate_scale) ||
        !IsCanonicalProjection(graph, *up, k, n, up_weight, up_scale)) {
      continue;
    }
    const size_t weight_bytes = SafeInt<size_t>(n) * blocks * 16;
    const size_t scale_bytes = SafeInt<size_t>(n) * blocks * sizeof(MLFloat16);
    NodeArg& weight = PackProjectionRows(graph, *gate_weight, *up_weight,
                                         std::array<int64_t, 3>{2 * n, blocks, 16}, weight_bytes);
    NodeArg& scale = PackProjectionRows(graph, *gate_scale, *up_scale,
                                        std::array<int64_t, 1>{2 * n * blocks}, scale_bytes);
    auto packed_type = *gate->OutputDefs()[0]->TypeAsProto();
    *packed_type.mutable_tensor_type()->mutable_shape() = *shape;
    packed_type.mutable_tensor_type()->mutable_shape()->mutable_dim(shape->dim_size() - 1)->set_dim_value(2 * n);
    NodeArg& packed_output = graph.GetOrCreateNodeArg(
        graph.GenerateNodeArgName("SwiGluProjectionFusion/output"), &packed_type);
    Node& projection = graph.AddNode(graph.GenerateNodeName("SwiGluProjectionFusion/MatMulNBits"),
                                     "MatMulNBits", "packed gate/up RTN4 projections",
                                     {graph.GetNode(gate->Index())->MutableInputDefs()[0], &weight, &scale}, {&packed_output},
                                     &gate->GetAttributes(), kMSDomain);
    projection.AddAttribute("N", 2 * n);
    projection.SetExecutionProviderType(kCudaExecutionProvider);
    Node& packed_swiglu = graph.AddNode(graph.GenerateNodeName("SwiGluProjectionFusion/SwiGLU"),
                                        "SwiGLU", swiglu->Description(), {&packed_output},
                                        swiglu->MutableOutputDefs(), &swiglu->GetAttributes(), kMSDomain);
    packed_swiglu.SetExecutionProviderType(swiglu->GetExecutionProviderType());
    graph_utils::FinalizeNodeFusion(graph, {*graph.GetNode(gate->Index()), *graph.GetNode(up->Index()), *swiglu},
                                    projection, packed_swiglu);
    graph.AddEdge(projection.Index(), packed_swiglu.Index(), 0, 0);
    modified = true;
  }
  return Status::OK();
}

}  // namespace onnxruntime
