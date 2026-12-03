// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

/**
 * @brief Rewrite QuickGelu(gate) * up to com.microsoft SwiGLU(gate, up).
 *
 * QuickGeluFusion first turns gate * Sigmoid(alpha * gate) into QuickGelu, so running after it
 * covers the decomposed SiLU gated MLP that exporters emit today.
 *
 * The fused node sets round_activation so QuickGelu's output is still rounded to the tensor type
 * before it meets `up`, which keeps the result identical to the unfused pair.
 */
class SwiGluFusion : public GraphTransformer {
 public:
  explicit SwiGluFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("SwiGluFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

// CUDA-only: pack closed same-X FP16 RTN4 projections (block32, aligned K, flat scales,
// no zero-point/g_idx/bias) into one MatMulNBits and the existing packed SwiGLU.
class SwiGluProjectionFusion : public GraphTransformer {
 public:
  explicit SwiGluProjectionFusion(
      const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("SwiGluProjectionFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(SwiGluProjectionFusion);
};

}  // namespace onnxruntime
