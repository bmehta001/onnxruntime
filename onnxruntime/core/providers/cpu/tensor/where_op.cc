// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/tensor/where_op.h"

#include <algorithm>
#include <type_traits>
#include "core/platform/threadpool.h"
#include "core/providers/cpu/math/element_wise_ops.h"  // for broadcast utilities

namespace onnxruntime {
// kernel builder functions
#define WHERE_VERSIONED_TYPED_KERNEL_WITH_TYPE_NAME(type, type_name)               \
  ONNX_CPU_OPERATOR_VERSIONED_TYPED_KERNEL(                                        \
      Where,                                                                       \
      9,                                                                           \
      15,                                                                          \
      type_name,                                                                   \
      KernelDefBuilder().TypeConstraint("T", DataTypeImpl::GetTensorType<type>()), \
      Where<type>)

#define WHERE_VERSIONED_TYPED_KERNEL(type) \
  WHERE_VERSIONED_TYPED_KERNEL_WITH_TYPE_NAME(type, type)

WHERE_VERSIONED_TYPED_KERNEL(uint8_t)
WHERE_VERSIONED_TYPED_KERNEL(uint32_t)
WHERE_VERSIONED_TYPED_KERNEL(int8_t)
WHERE_VERSIONED_TYPED_KERNEL(int32_t)
WHERE_VERSIONED_TYPED_KERNEL(int64_t)
WHERE_VERSIONED_TYPED_KERNEL(float)
WHERE_VERSIONED_TYPED_KERNEL(double)
WHERE_VERSIONED_TYPED_KERNEL_WITH_TYPE_NAME(std::string, string)

#define WHERE_TYPED_KERNEL_WITH_TYPE_NAME(type, type_name)                         \
  ONNX_CPU_OPERATOR_TYPED_KERNEL(                                                  \
      Where,                                                                       \
      16,                                                                          \
      type_name,                                                                   \
      KernelDefBuilder().TypeConstraint("T", DataTypeImpl::GetTensorType<type>()), \
      Where<type>)

#define WHERE_TYPED_KERNEL(type) \
  WHERE_TYPED_KERNEL_WITH_TYPE_NAME(type, type)

// start with a subset of types, enable more as needed...
WHERE_TYPED_KERNEL(uint8_t)
// WHERE_TYPED_KERNEL(uint16_t)
WHERE_TYPED_KERNEL(uint32_t)
// WHERE_TYPED_KERNEL(uint64_t)
WHERE_TYPED_KERNEL(int8_t)
// WHERE_TYPED_KERNEL(int16_t)
WHERE_TYPED_KERNEL(int32_t)
WHERE_TYPED_KERNEL(int64_t)
// WHERE_TYPED_KERNEL(MLFloat16)
// WHERE_TYPED_KERNEL(BFloat16)
WHERE_TYPED_KERNEL(float)
WHERE_TYPED_KERNEL(double)
WHERE_TYPED_KERNEL_WITH_TYPE_NAME(std::string, string)
// WHERE_TYPED_KERNEL(bool)

#undef WHERE_TYPED_KERNEL_WITH_TYPE_NAME
#undef WHERE_TYPED_KERNEL

namespace {

template <typename T, bool ScalarX, bool ScalarY>
void SelectSpan(const bool* condition, const T* x, const T* y, T* output, size_t count) {
  if constexpr (std::is_arithmetic_v<T>) {
    ConstEigenVectorArrayMap<bool> c(condition, count);
    EigenVectorArrayMap<T> result(output, count);
    if constexpr (ScalarX && ScalarY) {
      result = c.select(EigenVectorArrayMap<T>::PlainObject::Constant(count, *x), *y);
    } else if constexpr (ScalarX) {
      result = c.select(*x, ConstEigenVectorArrayMap<T>(y, count));
    } else if constexpr (ScalarY) {
      result = c.select(ConstEigenVectorArrayMap<T>(x, count), *y);
    } else {
      result = c.select(ConstEigenVectorArrayMap<T>(x, count), ConstEigenVectorArrayMap<T>(y, count));
    }
  } else {
    for (size_t i = 0; i < count; ++i) {
      output[i] = condition[i] ? x[ScalarX ? 0 : i] : y[ScalarY ? 0 : i];
    }
  }
}

template <typename T>
void SelectSpan(const bool* condition, const T* x, const T* y, T* output, size_t count,
                bool scalar_condition, bool scalar_x, bool scalar_y) {
  if (scalar_condition) {
    const T* selected = *condition ? x : y;
    if (*condition ? scalar_x : scalar_y) {
      std::fill_n(output, count, *selected);
    } else {
      std::copy_n(selected, count, output);
    }
  } else if (scalar_x) {
    if (scalar_y) {
      SelectSpan<T, true, true>(condition, x, y, output, count);
    } else {
      SelectSpan<T, true, false>(condition, x, y, output, count);
    }
  } else if (scalar_y) {
    SelectSpan<T, false, true>(condition, x, y, output, count);
  } else {
    SelectSpan<T, false, false>(condition, x, y, output, count);
  }
}
}  // namespace

template <typename T>
Status Where<T>::Compute(OpKernelContext* context) const {
  const auto& condition = *context->Input<Tensor>(0);
  const auto& x = *context->Input<Tensor>(1);
  const auto& y = *context->Input<Tensor>(2);
  const Broadcaster xy(x.Shape().GetDims(), y.Shape().GetDims());
  const Broadcaster combined(condition.Shape().GetDims(), xy.output_shape_);
  auto& output = *context->Output(0, TensorShape(combined.output_shape_));
  const ptrdiff_t count = narrow<ptrdiff_t>(output.Shape().Size());
  if (count == 0) {
    return Status::OK();
  }

  const auto* conditions = condition.Data<bool>();
  const auto* x_data = x.Data<T>();
  const auto* y_data = y.Data<T>();
  auto* output_data = output.MutableData<T>();
  const auto& c_iter = combined.iterator1_;
  const auto compute = [&](const BroadcastIterator& x_iter, const BroadcastIterator& y_iter) {
    const bool scalar_condition = c_iter.GetDeltasFront() == 0;
    const bool scalar_x = x_iter.GetDeltasFront() == 0;
    const bool scalar_y = y_iter.GetDeltasFront() == 0;
    const size_t span_size = static_cast<size_t>(
        std::min({c_iter.GetCountsFront(), x_iter.GetCountsFront(), y_iter.GetCountsFront()}));
    const auto select = [&](ptrdiff_t first, ptrdiff_t last) {
      auto c = c_iter;
      auto a = x_iter;
      auto b = y_iter;
      c.AdvanceBy(first);
      a.AdvanceBy(first);
      b.AdvanceBy(first);
      size_t offset = static_cast<size_t>(first);
      while (offset < static_cast<size_t>(last)) {
        // A worker can start inside a contiguous broadcast span.
        const size_t length = std::min(static_cast<size_t>(last) - offset, span_size - offset % span_size);
        SelectSpan(conditions + c.Current(), x_data + a.Current(), y_data + b.Current(),
                   output_data + offset, length, scalar_condition, scalar_x, scalar_y);
        c.AdvanceBy(length);
        a.AdvanceBy(length);
        b.AdvanceBy(length);
        offset += length;
      }
    };
    auto* thread_pool = context->GetOperatorThreadPool();
    // String assignment can allocate, so keep it on the calling thread.
    if (!std::is_arithmetic_v<T> || count < 1024 || !concurrency::ThreadPool::ShouldParallelize(thread_pool)) {
      select(0, count);
    } else {
      concurrency::ThreadPool::TryParallelFor(
          thread_pool, count, TensorOpCost{sizeof(bool) + 2.0 * sizeof(T), sizeof(T), 1.0}, select);
    }
  };
  if (xy.output_shape_ == combined.output_shape_) {
    compute(xy.iterator1_, xy.iterator2_);
  } else {
    const Broadcaster x_broadcast(x.Shape().GetDims(), combined.output_shape_);
    const Broadcaster y_broadcast(y.Shape().GetDims(), combined.output_shape_);
    compute(x_broadcast.iterator1_, y_broadcast.iterator1_);
  }

  return Status::OK();
}

}  // namespace onnxruntime
