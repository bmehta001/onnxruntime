// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/webgpu/webgpu_kernel.h"
#include "core/providers/webgpu/program.h"

namespace onnxruntime {
namespace webgpu {

class CumSumProgram final : public Program<CumSumProgram> {
 public:
  CumSumProgram() : Program{"CumSum"} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"output_size", ProgramUniformVariableDataType::Uint32},
                                          {"axis", ProgramUniformVariableDataType::Uint32},
                                          {"exclusive", ProgramUniformVariableDataType::Uint32},
                                          {"reverse", ProgramUniformVariableDataType::Uint32});
};

// Scans each [outer, axis, inner] lane with one workgroup, carrying the running total across chunks so the
// work is linear in the axis length instead of quadratic.
class CumSumScanProgram final : public Program<CumSumScanProgram> {
 public:
  CumSumScanProgram(uint32_t workgroup_size, uint32_t items_per_thread, bool exclusive, bool reverse)
      : Program{"CumSumScan"}, workgroup_size_{workgroup_size}, items_per_thread_{items_per_thread}, exclusive_{exclusive}, reverse_{reverse} {}

  Status GenerateShaderCode(ShaderHelper& sh) const override;

  WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES({"num_lanes", ProgramUniformVariableDataType::Uint32},
                                          {"axis_size", ProgramUniformVariableDataType::Uint32},
                                          {"inner_size", ProgramUniformVariableDataType::Uint32});

 private:
  uint32_t workgroup_size_;
  uint32_t items_per_thread_;
  bool exclusive_;
  bool reverse_;
};

class CumSum final : public WebGpuKernel {
 public:
  CumSum(const OpKernelInfo& info) : WebGpuKernel(info) {
    exclusive_ = info.GetAttrOrDefault<int64_t>("exclusive", 0);
    reverse_ = info.GetAttrOrDefault<int64_t>("reverse", 0);
  }

  Status ComputeInternal(ComputeContext& context) const override;

 private:
  int64_t exclusive_;
  int64_t reverse_;
};

}  // namespace webgpu
}  // namespace onnxruntime