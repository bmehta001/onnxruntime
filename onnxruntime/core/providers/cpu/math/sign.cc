// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <type_traits>

#include <gsl/gsl>

#include "core/common/common.h"
#include "core/framework/data_types.h"
#include "core/framework/element_type_lists.h"
#include "core/framework/math.h"
#include "core/framework/op_kernel.h"
#include "core/platform/threadpool.h"
#include "core/providers/op_kernel_type_control.h"
#include "core/util/math.h"

using namespace ::onnxruntime::common;
using namespace ONNX_NAMESPACE;
namespace onnxruntime {

namespace op_kernel_type_control {
ORT_SPECIFY_OP_KERNEL_ARG_DEFAULT_TYPE_LIST_ALL_OPSETS(
    kCpuExecutionProvider, kOnnxDomain, Sign, Input, 0, element_type_lists::AllNumeric);
}

using EnabledSignDataTypes = ORT_OP_KERNEL_ARG_ENABLED_TYPE_LIST_ALL_OPSETS(
    kCpuExecutionProvider, kOnnxDomain, Sign, Input, 0);

class Sign final : public OpKernel {
 public:
  explicit Sign(const OpKernelInfo& info) : OpKernel(info) {}

  Status Compute(OpKernelContext* ctx) const override;
};

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    Sign,
    9,
    12,
    KernelDefBuilder().TypeConstraint("T",
                                      BuildKernelDefConstraintsFromTypeList<EnabledSignDataTypes>()),
    Sign);

ONNX_CPU_OPERATOR_KERNEL(
    Sign,
    13,
    KernelDefBuilder().TypeConstraint("T",
                                      BuildKernelDefConstraintsFromTypeList<EnabledSignDataTypes>()),
    Sign);

namespace sign_internal {
template <class T>
struct CallSignImpl {
  void operator()(const Tensor* input, Tensor* output, concurrency::ThreadPool* tp) const {
    const auto* input_data = input->Data<T>();
    auto* output_data = output->MutableData<T>();
    const auto size = onnxruntime::narrow<std::ptrdiff_t>(input->Shape().Size());
    const TensorOpCost cost{static_cast<double>(sizeof(T)), static_cast<double>(sizeof(T)), 2.0};
    concurrency::ThreadPool::TryParallelFor(
        tp, size, cost, [input_data, output_data](std::ptrdiff_t first, std::ptrdiff_t last) {
          EigenVectorMap<T>(output_data + first, last - first) =
              ConstEigenVectorMap<T>(input_data + first, last - first).array().cwiseSign();
        });
  }
};

template <>
struct CallSignImpl<MLFloat16> {
  void operator()(const Tensor* input, Tensor* output, concurrency::ThreadPool* tp) const {
    const auto* input_data = input->Data<MLFloat16>();
    auto output_data = output->MutableData<MLFloat16>();
    const auto size = onnxruntime::narrow<std::ptrdiff_t>(input->Shape().Size());
    const TensorOpCost cost{static_cast<double>(sizeof(MLFloat16)), static_cast<double>(sizeof(MLFloat16)), 2.0};
    concurrency::ThreadPool::TryParallelFor(
        tp, size, cost, [input_data, output_data](std::ptrdiff_t first, std::ptrdiff_t last) {
          std::transform(input_data + first, input_data + last, output_data + first, [](const MLFloat16& val) {
            // Return 0 as TF does for NaN.
            if (val.IsNaNOrZero()) return MLFloat16::Zero;
            return (val.IsNegative()) ? MLFloat16::MinusOne : MLFloat16::One;
          });
        });
  }
};

template <>
struct CallSignImpl<BFloat16> {
  void operator()(const Tensor* input, Tensor* output, concurrency::ThreadPool* tp) const {
    const auto* input_data = input->Data<BFloat16>();
    auto output_data = output->MutableData<BFloat16>();
    const auto size = onnxruntime::narrow<std::ptrdiff_t>(input->Shape().Size());
    const TensorOpCost cost{static_cast<double>(sizeof(BFloat16)), static_cast<double>(sizeof(BFloat16)), 2.0};
    concurrency::ThreadPool::TryParallelFor(
        tp, size, cost, [input_data, output_data](std::ptrdiff_t first, std::ptrdiff_t last) {
          std::transform(input_data + first, input_data + last, output_data + first, [](const BFloat16& val) {
            // Return 0 as TF does for NaN.
            if (val.IsNaNOrZero()) return BFloat16::Zero;
            return (val.IsNegative()) ? BFloat16::MinusOne : BFloat16::One;
          });
        });
  }
};
}  // namespace sign_internal

Status Sign::Compute(OpKernelContext* ctx) const {
  using namespace sign_internal;

  auto input = ctx->Input<Tensor>(0);
  auto output = ctx->Output(0, input->Shape());

  const auto dtype = input->GetElementType();
  utils::MLTypeCallDispatcherFromTypeList<EnabledSignDataTypes> t_disp(dtype);
  t_disp.Invoke<CallSignImpl>(input, output, ctx->GetOperatorThreadPool());

  return Status::OK();
}

}  // namespace onnxruntime
