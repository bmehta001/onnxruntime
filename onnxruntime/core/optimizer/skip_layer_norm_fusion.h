// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

/**
@Class SkipLayerNormFusion

Rewrite graph fusing Add + Layer Normalization subgraph to a single SkipLayerNormalization node.

*/
class SkipLayerNormFusion : public GraphTransformer {
 public:
  explicit SkipLayerNormFusion(const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("SkipLayerNormFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

/** Fuse concrete equal-shaped rank-3 CUDA FP16 Add and last-axis RMS normalization with FP32 statistics.
    Shared residual sums are preserved as optional output 3; CPU and unproven shapes are excluded. */
class SkipSimplifiedLayerNormFusion : public GraphTransformer {
 public:
  explicit SkipSimplifiedLayerNormFusion(
      const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("SkipSimplifiedLayerNormFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;

 private:
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(SkipSimplifiedLayerNormFusion);
};

}  // namespace onnxruntime
