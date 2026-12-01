// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/nn/instance_norm.h"
#include "core/providers/cpu/nn/instance_norm_helper.h"
#include "core/platform/threadpool.h"
#include "core/util/math_cpuonly.h"
using namespace ::onnxruntime::common;

namespace onnxruntime {

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    InstanceNormalization,
    6,
    21,
    KernelDefBuilder().TypeConstraint("T", DataTypeImpl::GetTensorType<float>()),
    InstanceNorm<float>);

ONNX_CPU_OPERATOR_KERNEL(
    InstanceNormalization,
    22,
    KernelDefBuilder().TypeConstraint("T", DataTypeImpl::GetTensorType<float>()),
    InstanceNorm<float>);

template <>
Status InstanceNorm<float>::Compute(OpKernelContext* p_op_kernel_context) const {
  const auto* input = p_op_kernel_context->Input<Tensor>(0);
  const auto* scale = p_op_kernel_context->Input<Tensor>(1);
  const auto* B = p_op_kernel_context->Input<Tensor>(2);

  ORT_RETURN_IF_ERROR(InstanceNormHelper::ValidateInputs(input, scale, B));
  const int64_t C = input->Shape().GetDims()[1];
  const int64_t W = input->Shape().SizeFromDimension(2);

  const TensorShape& x_shape = input->Shape();
  Tensor* Y = p_op_kernel_context->Output(0, x_shape);
  if (x_shape.Size() == 0) {
    return Status::OK();
  }

  const auto* x_data = input->Data<float>();
  const auto* scale_data = scale->Data<float>();
  const auto* bias_data = B->Data<float>();
  auto* y_data = Y->MutableData<float>();
  const auto normalize = [&](ptrdiff_t first, ptrdiff_t last) {
    for (ptrdiff_t i = first; i < last; ++i) {
      ConstEigenVectorArrayMap<float> Xi(x_data + W * i, onnxruntime::narrow<size_t>(W));
      const float Xi_mean = Xi.mean();
      const float squared_norm = (Xi - Xi_mean).matrix().squaredNorm();
      const float inv_stdev = 1.0f / std::sqrt(squared_norm / W + epsilon_);
      EigenVectorArrayMap<float> Yi(y_data + W * i, onnxruntime::narrow<size_t>(W));
      const float channel_scale = inv_stdev * scale_data[i % C];
      const float channel_shift = bias_data[i % C] - Xi_mean * channel_scale;
      Yi = Xi * channel_scale + channel_shift;
    }
  };
  const ptrdiff_t rows = narrow<ptrdiff_t>(x_shape.SizeToDimension(2));
  auto* thread_pool = p_op_kernel_context->GetOperatorThreadPool();
  if (rows == 1 || !concurrency::ThreadPool::ShouldParallelize(thread_pool)) {
    normalize(0, rows);
  } else {
    const double row_elements = static_cast<double>(W);
    concurrency::ThreadPool::TryParallelFor(
        thread_pool, rows,
        TensorOpCost{3.0 * row_elements * sizeof(float), row_elements * sizeof(float), 10.0 * row_elements}, normalize);
  }

  return Status::OK();
}
}  // namespace onnxruntime
