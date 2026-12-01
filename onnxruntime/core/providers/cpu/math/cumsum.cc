// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>

#include "cumsum.h"
#include "core/common/safeint.h"
#include "core/providers/common.h"
#include "core/providers/cpu/tensor/utils.h"
#include "core/framework/op_kernel.h"
#include "core/framework/tensorprotoutils.h"
#include "core/platform/threadpool.h"

using namespace onnxruntime;

namespace onnxruntime {

ONNX_CPU_OPERATOR_VERSIONED_TYPED_KERNEL(
    CumSum,
    11,
    13,
    float,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<float>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<float>);

ONNX_CPU_OPERATOR_VERSIONED_TYPED_KERNEL(
    CumSum,
    11,
    13,
    double,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<double>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<double>);

ONNX_CPU_OPERATOR_VERSIONED_TYPED_KERNEL(
    CumSum,
    11,
    13,
    int32_t,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<int32_t>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<int32_t>);

ONNX_CPU_OPERATOR_VERSIONED_TYPED_KERNEL(
    CumSum,
    11,
    13,
    int64_t,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<int64_t>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<int64_t>);

// Opset 14 kernels
ONNX_CPU_OPERATOR_TYPED_KERNEL(
    CumSum,
    14,
    float,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<float>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<float>);

ONNX_CPU_OPERATOR_TYPED_KERNEL(
    CumSum,
    14,
    double,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<double>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<double>);

ONNX_CPU_OPERATOR_TYPED_KERNEL(
    CumSum,
    14,
    int32_t,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<int32_t>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<int32_t>);

ONNX_CPU_OPERATOR_TYPED_KERNEL(
    CumSum,
    14,
    int64_t,
    KernelDefBuilder()
        .TypeConstraint("T", DataTypeImpl::GetTensorType<int64_t>())
        .TypeConstraint("T2", std::vector<MLDataType>{DataTypeImpl::GetTensorType<int32_t>(),
                                                      DataTypeImpl::GetTensorType<int64_t>()}),
    CumSum<int64_t>);

namespace {
template <typename T>
void ScanSlice(const T* input, T* output, int64_t dim, int64_t stride, int64_t length,
               bool exclusive, bool reverse) {
  const int64_t direction = reverse ? -1 : 1;
  const int64_t first_axis = reverse ? dim - 1 : 0;
  if (exclusive) {
    std::fill_n(output + first_axis * stride, length, T{});
  } else {
    std::copy_n(input + first_axis * stride, length, output + first_axis * stride);
  }
  for (int64_t k = 1; k < dim; ++k) {
    const int64_t index = first_axis + k * direction;
    auto* y = output + index * stride;
    const auto* previous = y - direction * stride;
    const auto* x = input + (exclusive ? index - direction : index) * stride;
    for (int64_t j = 0; j < length; ++j) {
      y[j] = previous[j] + x[j];
    }
  }
}
}  // namespace

template <typename T>
CumSum<T>::CumSum(const OpKernelInfo& info) : OpKernel(info), exclusive_(), reverse_() {
  int64_t exclusive = 0;
  auto status = info.GetAttr("exclusive", &exclusive);
  if (status.IsOK()) {
    if (exclusive == 1 || exclusive == 0) {
      exclusive_ = exclusive;
    } else {
      ORT_THROW("attribute exclusive can only be 0 or 1");
    }
  }
  int64_t reverse = 0;
  status = info.GetAttr("reverse", &reverse);
  if (status.IsOK()) {
    if (reverse == 1 || reverse == 0) {
      reverse_ = reverse;
    } else {
      ORT_THROW("attribute reverse can only be 0 or 1");
    }
  }
}

template <typename T>
Status CumSum<T>::Compute(OpKernelContext* ctx) const {
  const Tensor* input = ctx->Input<Tensor>(0);   // input tensor
  size_t rank = input->Shape().NumDimensions();  // the rank of the input/output
  if (rank == 0)
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "Cannot apply CumSum operator on a scalar");

  const Tensor* axis_tensor = ctx->Input<Tensor>(1);  // axis input tensor

  TensorShape output_shape(input->Shape());
  auto& output_tensor = *ctx->Output(0, output_shape);  // output tensor

  // output tensor's size is 0, nothing to fill - return
  if (output_shape.Size() == 0)
    return Status::OK();

  int64_t axis_input = 0;
  ORT_THROW_IF_ERROR(cumsum_op::GetAxis(axis_tensor, rank, axis_input));

  const size_t axis = onnxruntime::narrow<size_t>(axis_input);
  const int64_t dim = input->Shape()[axis];
  const int64_t upper_dim_count = input->Shape().SizeToDimension(axis);
  const int64_t lower_dim_size = input->Shape().SizeFromDimension(axis + 1);
  const auto* input_data = input->Data<T>();
  auto* output_data = output_tensor.MutableData<T>();
  const int64_t direction = reverse_ ? -1 : 1;
  const int64_t first_axis = reverse_ ? dim - 1 : 0;
  auto* thread_pool = ctx->GetOperatorThreadPool();
  const bool parallel = concurrency::ThreadPool::ShouldParallelize(thread_pool);

  if (lower_dim_size == 1) {
    const auto scan = [&](ptrdiff_t first, ptrdiff_t last) {
      for (ptrdiff_t outer = first; outer < last; ++outer) {
        const auto* x = input_data + outer * dim;
        auto* y = output_data + outer * dim;
        T sum = exclusive_ ? T{} : x[first_axis];
        y[first_axis] = sum;
        for (int64_t k = 1; k < dim; ++k) {
          const int64_t index = first_axis + k * direction;
          sum += x[exclusive_ ? index - direction : index];
          y[index] = sum;
        }
      }
    };
    const ptrdiff_t rows = narrow<ptrdiff_t>(upper_dim_count);
    if (rows == 1 || !parallel) {
      scan(0, rows);
    } else {
      concurrency::ThreadPool::TryParallelFor(
          thread_pool, rows,
          TensorOpCost{static_cast<double>(dim) * sizeof(T),
                       static_cast<double>(dim) * sizeof(T), static_cast<double>(dim)},
          scan);
    }
    return Status::OK();
  }

  if (!parallel) {
    for (int64_t outer = 0; outer < upper_dim_count; ++outer) {
      const int64_t base = outer * dim * lower_dim_size;
      ScanSlice(input_data + base, output_data + base, dim, lower_dim_size, lower_dim_size, exclusive_, reverse_);
    }
    return Status::OK();
  }

  // Split independent inner lanes, never the scan axis, to preserve summation order.
  constexpr int64_t tile_size = 1024;
  const int64_t tiles = (lower_dim_size - 1) / tile_size + 1;
  const ptrdiff_t tasks = SafeInt<ptrdiff_t>(upper_dim_count) * tiles;
  const auto scan = [&](ptrdiff_t first, ptrdiff_t last) {
    for (ptrdiff_t task = first; task < last; ++task) {
      const int64_t outer = task / tiles;
      const int64_t inner = (task % tiles) * tile_size;
      const int64_t length = std::min(tile_size, lower_dim_size - inner);
      const int64_t base = outer * dim * lower_dim_size + inner;
      ScanSlice(input_data + base, output_data + base, dim, lower_dim_size, length, exclusive_, reverse_);
    }
  };
  if (tasks == 1) {
    scan(0, tasks);
  } else {
    const double tile_elements = static_cast<double>(dim) * std::min(tile_size, lower_dim_size);
    concurrency::ThreadPool::TryParallelFor(
        thread_pool, tasks, TensorOpCost{2 * tile_elements * sizeof(T), tile_elements * sizeof(T), tile_elements}, scan);
  }

  return Status::OK();
}

};  // namespace onnxruntime
