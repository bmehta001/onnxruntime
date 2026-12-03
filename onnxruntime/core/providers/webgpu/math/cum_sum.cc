// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/math/cum_sum.h"

#include <string>

#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime {
namespace webgpu {

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    CumSum,
    kOnnxDomain,
    11, 13,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes())
        .TypeConstraint("T2", {DataTypeImpl::GetTensorType<int32_t>(),
                               DataTypeImpl::GetTensorType<int64_t>()})
        .InputMemoryType(OrtMemTypeCPU, 1),
    CumSum);

ONNX_OPERATOR_KERNEL_EX(
    CumSum,
    kOnnxDomain,
    14,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedNumberTypes())
        .TypeConstraint("T2", {DataTypeImpl::GetTensorType<int32_t>(),
                               DataTypeImpl::GetTensorType<int64_t>()})
        .InputMemoryType(OrtMemTypeCPU, 1),
    CumSum);

Status CumSumProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper& input = shader.AddInput("input", ShaderUsage::UseUniform);
  const ShaderVariableHelper& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);

  shader.MainFunctionBody() << shader.GuardAgainstOutOfBoundsWorkgroupSizes("uniforms.output_size")
                            << "var input_indices = " << input.OffsetToIndices("global_idx") << ";\n"
                            << "var sum : output_value_t = 0;\n"
                            << "var first : i32 = 0;\n"
                            << "if (uniforms.reverse == 1) {\n"
                            << "  first = i32(" + input.IndicesGet("input_indices", "uniforms.axis") + ");\n"
                            << "  if (uniforms.exclusive == 1) { first += 1; }\n"
                            << "}\n\n"
                            << "var last : i32 = 0;\n"
                            << "if (uniforms.reverse == 1) {\n"
                            << "  last = i32(" << GetElementAt("uniforms.input_shape", "uniforms.axis", input.Rank()) << ");\n"
                            << "} else {\n"
                            << "  last = i32(" + input.IndicesGet("input_indices", "uniforms.axis") + ");\n"
                            << "  if (uniforms.exclusive == 0) { last += 1; }\n"
                            << "}\n\n"
                            << "for (var i : i32 = first; i < last; i++) {\n"
                            << "  " << input.IndicesSet("input_indices", "uniforms.axis", "u32(i)") << ";\n"
                            << "  sum = sum + " << input.GetByIndices("input_indices") << ";\n"
                            << "}\n"
                            << output.SetByOffset("global_idx", "sum");

  return Status::OK();
}

Status CumSumScanProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const ShaderVariableHelper& input = shader.AddInput("input", ShaderUsage::UseUniform);
  const ShaderVariableHelper& output = shader.AddOutput("output", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const bool multi_item = items_per_thread_ > 1;

  const auto position = [this](const char* scan_index) {
    return reverse_ ? std::string{"uniforms.axis_size - 1u - "} + scan_index : std::string{scan_index};
  };

  shader.AdditionalImplementation() << "const scan_workgroup_size : u32 = " << workgroup_size_ << "u;\n"
                                    << "const items_per_thread : u32 = " << items_per_thread_ << "u;\n"
                                    << "var<workgroup> scan_buffer : array<output_value_t, " << workgroup_size_ << ">;\n";

  // workgroup_idx is uniform across the workgroup, so this early return keeps the barriers below in uniform control flow.
  shader.MainFunctionBody() << "if (workgroup_idx >= uniforms.num_lanes) { return; }\n"
                            << "let outer = workgroup_idx / uniforms.inner_size;\n"
                            << "let inner = workgroup_idx % uniforms.inner_size;\n"
                            << "let lane_base = outer * uniforms.axis_size * uniforms.inner_size + inner;\n"
                            << "var carry = output_value_t(0);\n"
                            << "for (var chunk = 0u; chunk < uniforms.axis_size; chunk += scan_workgroup_size * items_per_thread) {\n"
                            << "  var value = output_value_t(0);\n";
  if (multi_item) {
    shader.MainFunctionBody() << "  let thread_start = chunk + local_idx * items_per_thread;\n"
                              << "  var partial : array<output_value_t, items_per_thread>;\n"
                              << "  for (var item = 0u; item < items_per_thread; item++) {\n"
                              << "    let k = thread_start + item;\n";
  } else {
    shader.MainFunctionBody() << "  let k = chunk + local_idx;\n";
  }
  if (exclusive_) {
    shader.MainFunctionBody() << "    if (k > 0u && k <= uniforms.axis_size) {\n"
                              << "      let source_k = k - 1u;\n";
  } else {
    shader.MainFunctionBody() << "    if (k < uniforms.axis_size) {\n"
                              << "      let source_k = k;\n";
  }
  shader.MainFunctionBody() << "      value " << (multi_item ? "+= " : "= ")
                            << input.GetByOffset("lane_base + (" + position("source_k") + ") * uniforms.inner_size")
                            << ";\n    }\n";
  if (multi_item) {
    shader.MainFunctionBody() << "    partial[item] = value;\n"
                              << "  }\n";
  }
  // Only thread totals need to be exchanged through workgroup memory.
  shader.MainFunctionBody() << "  scan_buffer[local_idx] = value;\n"
                            << "  workgroupBarrier();\n"
                            << "  for (var offset = 1u; offset < scan_workgroup_size; offset = offset << 1u) {\n"
                            << "    var addend = output_value_t(0);\n"
                            << "    if (local_idx >= offset) { addend = scan_buffer[local_idx - offset]; }\n"
                            << "    workgroupBarrier();\n"
                            << "    scan_buffer[local_idx] = scan_buffer[local_idx] + addend;\n"
                            << "    workgroupBarrier();\n"
                            << "  }\n";
  const auto output_offset = "lane_base + (" + position("k") + ") * uniforms.inner_size";
  if (multi_item) {
    shader.MainFunctionBody() << "  var prefix = carry;\n"
                              << "  if (local_idx > 0u) { prefix += scan_buffer[local_idx - 1u]; }\n"
                              << "  for (var item = 0u; item < items_per_thread; item++) {\n"
                              << "    let k = thread_start + item;\n"
                              << "    if (k < uniforms.axis_size) {\n"
                              << "      " << output.SetByOffset(output_offset, "prefix + partial[item]") << ";\n"
                              << "    }\n"
                              << "  }\n";
  } else {
    shader.MainFunctionBody() << "  if (k < uniforms.axis_size) {\n"
                              << "    " << output.SetByOffset(output_offset, "carry + scan_buffer[local_idx]") << ";\n"
                              << "  }\n";
  }
  shader.MainFunctionBody() << "  carry = carry + scan_buffer[scan_workgroup_size - 1u];\n"
                            << "  workgroupBarrier();\n"
                            << "}\n";

  return Status::OK();
}

Status CumSum::ComputeInternal(ComputeContext& context) const {
  const auto* input_tensor = context.Input(0);
  const TensorShape& input_shape = input_tensor->Shape();
  int64_t input_rank = input_shape.NumDimensions();

  const auto* axis_tensor = context.Input(1);
  int64_t axis;
  if (axis_tensor->DataType() == DataTypeImpl::GetType<int64_t>()) {
    axis = axis_tensor->Data<int64_t>()[0];
  } else {
    axis = static_cast<int64_t>(axis_tensor->Data<int>()[0]);
  };

  ORT_ENFORCE(-input_rank <= axis && axis < input_rank, "Axes attribute must be within range -input_rank <= axis < input_rank.");
  // Handle negative axis
  if (axis < 0) {
    axis += input_rank;
  }

  auto* output_tensor = context.Output(0, input_shape);
  int64_t output_size = output_tensor->Shape().Size();

  if (output_size == 0) {
    return Status::OK();
  }

  const int64_t axis_size = input_shape[static_cast<size_t>(axis)];
  // Short scans are cheaper with one invocation per output, which keeps full occupancy and coalesced access.
  // Profiling showed the workgroup scan breaking even around 256 elements per scan.
  constexpr int64_t kMaxPerElementAxisSize = 256;
  if (axis_size > kMaxPerElementAxisSize) {
    const int64_t inner_size = input_shape.SizeFromDimension(static_cast<size_t>(axis) + 1);
    const int64_t num_lanes = output_size / axis_size;
    // More items per thread reduce barriers for contiguous scans. For strided scans the extra
    // loads per thread can offset that gain.
    const bool multi_item = inner_size == 1 &&
                            (input_tensor->IsDataType<float>() || input_tensor->IsDataType<int32_t>());
    const uint32_t workgroup_size = multi_item ? 64 : 256;
    const uint32_t items_per_thread = multi_item ? 8 : 1;
    const TensorShape flat_shape{output_size};
    const bool exclusive = exclusive_ != 0;
    const bool reverse = reverse_ != 0;
    CumSumScanProgram program{workgroup_size, items_per_thread, exclusive, reverse};
    program
        .CacheHint(workgroup_size, items_per_thread, exclusive, reverse)
        .AddInput({input_tensor, ProgramTensorMetadataDependency::TypeAndRank, flat_shape, 1})
        .AddOutput({output_tensor, ProgramTensorMetadataDependency::TypeAndRank, flat_shape, 1})
        .SetDispatchGroupSize(static_cast<uint32_t>(num_lanes))
        .SetWorkgroupSize(workgroup_size)
        .AddUniformVariables({{static_cast<uint32_t>(num_lanes)},
                              {static_cast<uint32_t>(axis_size)},
                              {static_cast<uint32_t>(inner_size)}});
    return context.RunProgram(program);
  }

  CumSumProgram program{};
  program
      .AddInput({input_tensor})
      .AddOutput({output_tensor, ProgramTensorMetadataDependency::TypeAndRank})
      .SetDispatchGroupSize((output_size + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE)
      .AddUniformVariables({{static_cast<uint32_t>(output_size)},
                            {static_cast<uint32_t>(axis)},
                            {static_cast<uint32_t>(exclusive_)},
                            {static_cast<uint32_t>(reverse_)}});
  return context.RunProgram(program);
}

}  // namespace webgpu
}  // namespace onnxruntime
