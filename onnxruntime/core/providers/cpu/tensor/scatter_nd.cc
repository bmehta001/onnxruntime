// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/tensor/scatter_nd.h"

#include <algorithm>
#include <atomic>
#include <type_traits>

#include "core/framework/element_type_lists.h"
#include "core/framework/op_kernel_type_control_utils.h"
#include "core/platform/threadpool.h"
#include "core/providers/op_kernel_type_control.h"
#include "core/providers/cpu/tensor/utils.h"

namespace onnxruntime {

namespace op_kernel_type_control {
ORT_SPECIFY_OP_KERNEL_ARG_DEFAULT_TYPE_LIST_ALL_OPSETS(
    kCpuExecutionProvider, kOnnxDomain, ScatterND, Input, 0,
    element_type_lists::All);
}

using EnabledScatterNDDataTypes = ORT_OP_KERNEL_ARG_ENABLED_TYPE_LIST_ALL_OPSETS(
    kCpuExecutionProvider, kOnnxDomain, ScatterND, Input, 0);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    ScatterND,
    11,
    12,
    KernelDefBuilder()
        .MayInplace(0, 0)
        .TypeConstraint("T",
                        BuildKernelDefConstraintsFromTypeList<EnabledScatterNDDataTypes>()),
    ScatterND);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    ScatterND,
    13,
    15,
    KernelDefBuilder()
        .MayInplace(0, 0)
        .TypeConstraint("T",
                        BuildKernelDefConstraintsFromTypeList<EnabledScatterNDDataTypes>()),
    ScatterND);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    ScatterND,
    16,
    17,
    KernelDefBuilder()
        .MayInplace(0, 0)
        .TypeConstraint("T",
                        BuildKernelDefConstraintsFromTypeList<EnabledScatterNDDataTypes>()),
    ScatterND);

ONNX_CPU_OPERATOR_KERNEL(
    ScatterND,
    18,
    KernelDefBuilder()
        .MayInplace(0, 0)
        .TypeConstraint("T",
                        BuildKernelDefConstraintsFromTypeList<EnabledScatterNDDataTypes>()),
    ScatterND);

namespace {

template <typename TData>
struct Prepare {
  const TData* input_base = nullptr;
  TData* output_base = nullptr;
  uint64_t element_to_copy = 0;
  std::vector<uint64_t> element_offsets;
  bool serialize_updates = false;
};

// Large copies are memory-bandwidth bound; a single thread cannot saturate it.
void CopyBytes(void* dst, const void* src, size_t bytes, concurrency::ThreadPool* tp) {
  constexpr size_t kBlockBytes = 64 * 1024;
  const auto num_blocks = static_cast<std::ptrdiff_t>((bytes + kBlockBytes - 1) / kBlockBytes);
  concurrency::ThreadPool::TryParallelFor(
      tp, num_blocks, TensorOpCost{static_cast<double>(kBlockBytes), static_cast<double>(kBlockBytes), 0.0},
      [&](std::ptrdiff_t first, std::ptrdiff_t last) {
        const size_t begin = static_cast<size_t>(first) * kBlockBytes;
        const size_t end = std::min(bytes, static_cast<size_t>(last) * kBlockBytes);
        memcpy(static_cast<char*>(dst) + begin, static_cast<const char*>(src) + begin, end - begin);
      });
}

template <typename TData>
Status PrepareForCompute(OpKernelContext* context, concurrency::ThreadPool* tp, Prepare<TData>& p) {
  const auto* input_tensor = context->Input<Tensor>(0);
  const auto* indice_tensor = context->Input<Tensor>(1);
  const auto* update_tensor = context->Input<Tensor>(2);

  const auto& input_shape = input_tensor->Shape();
  const auto& indice_shape = indice_tensor->Shape();
  const auto& update_shape = update_tensor->Shape();

  ORT_RETURN_IF_ERROR(ScatterND::ValidateShapes(input_shape, indice_shape, update_shape));

  auto output_tensor = context->Output(0, input_shape);

  const auto* src_base = input_tensor->Data<TData>();
  auto* dst_base = output_tensor->MutableData<TData>();

  // Re-use input for output. If input/output Tensor* are the same, do not copy.
  if (src_base != dst_base && input_shape.Size() > 0) {
    if constexpr (std::is_same_v<TData, std::string>) {
      std::copy(src_base, src_base + input_shape.Size(), dst_base);
    } else {
      CopyBytes(dst_base, src_base, input_tensor->SizeInBytes(), tp);
    }
  }

  const size_t last_indice_dimension = onnxruntime::narrow<size_t>(indice_shape[indice_shape.NumDimensions() - 1]);
  const TensorPitches input_strides(input_shape);
  const auto input_dims = input_shape.GetDims();

  p.element_to_copy = input_shape.SizeFromDimension(last_indice_dimension);
  p.serialize_updates = last_indice_dimension == 0;
  p.input_base = update_tensor->Data<TData>();
  p.output_base = dst_base;

  const int64_t* indices = indice_tensor->Data<int64_t>();
  const auto offset_count = indice_shape.SizeToDimension(indice_shape.NumDimensions() - 1);
  p.element_offsets.resize(onnxruntime::narrow<size_t>(offset_count));
  uint64_t* offsets = p.element_offsets.data();

  // When several indices are invalid, which one is reported depends on thread scheduling.
  std::atomic<bool> found_error{false};
  std::atomic<int64_t> bad_index{0};
  const double index_bytes = static_cast<double>(last_indice_dimension * sizeof(int64_t));
  concurrency::ThreadPool::TryParallelFor(
      tp, onnxruntime::narrow<std::ptrdiff_t>(offset_count),
      TensorOpCost{index_bytes, static_cast<double>(sizeof(uint64_t)), 4.0 * last_indice_dimension},
      [&](std::ptrdiff_t first, std::ptrdiff_t last) {
        for (std::ptrdiff_t i = first; i < last; ++i) {
          const int64_t* index = indices + static_cast<size_t>(i) * last_indice_dimension;
          int64_t offset = 0;
          for (size_t j = 0; j < last_indice_dimension; ++j) {
            int64_t value = index[j];
            const int64_t dim = input_dims[j];
            if (value < -dim || value >= dim) {
              bool expected = false;
              if (found_error.compare_exchange_strong(expected, true)) {
                bad_index.store(value, std::memory_order_relaxed);
              }
              return;
            }
            if (value < 0) {
              value += dim;
            }
            offset += value * input_strides[j];
          }
          offsets[i] = static_cast<uint64_t>(offset);
        }
      });

  if (found_error.load()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "invalid indice found, indice = ", bad_index.load());
  }
  return Status::OK();
}

}  // namespace

template <class T>
struct Func_Copy_ND {
  void operator()(T* a, const T* b, uint64_t element_to_copy) const {
    if (element_to_copy == 1) {
      *a = *b;
      return;
    }
    memcpy(a, b, SafeInt<size_t>(element_to_copy) * sizeof(T));
  }
};

template <>
struct Func_Copy_ND<std::string> {
  void operator()(std::string* a, const std::string* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0)
      (*a++) = (*b++);
  }
};

template <class T>
struct Func_Add_ND {
  void operator()(T* a, const T* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0)
      (*a++) += (*b++);
  }
};

template <>
struct Func_Add_ND<bool> {
  void operator()(bool* a, const bool* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0)
      (*a++) |= (*b++);
  }
};

template <>
struct Func_Add_ND<MLFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(MLFloat16*, const MLFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: MLFloat16 data type is not supported with ScatterND opset 16 when reduction is 'add'.");
  }
};

template <>
struct Func_Add_ND<BFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(BFloat16*, const BFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: BFloat16 data type is not supported with ScatterND opset 16 when reduction is 'add'.");
  }
};

template <class T>
struct Func_Mul_ND {
  void operator()(T* a, const T* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0)
      (*a++) *= (*b++);
  }
};

template <>
struct Func_Mul_ND<bool> {
  void operator()(bool* a, const bool* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0)
      (*a++) &= (*b++);
  }
};

template <>
struct Func_Mul_ND<std::string> {
  static constexpr bool kUnsupported = true;
  void operator()(std::string*, const std::string*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: string data type is not supported with ScatterND opset 16 when reduction is 'mul'.");
  }
};

template <>
struct Func_Mul_ND<MLFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(MLFloat16*, const MLFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: MLFloat16 data type is not supported with ScatterND opset 16 when reduction is 'mul'.");
  }
};

template <>
struct Func_Mul_ND<BFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(BFloat16*, const BFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: BFloat16 data type is not supported with ScatterND opset 16 when reduction is 'mul'.");
  }
};

template <class T>
struct Func_Min_ND {
  void operator()(T* a, const T* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0) {
      (*a) = (*a) < (*b) ? (*a) : (*b);
      a++;
      b++;
    }
  }
};

template <>
struct Func_Min_ND<bool> {
  static constexpr bool kUnsupported = true;
  void operator()(bool*, const bool*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: bool data type is not supported with ScatterND opset 18 when reduction is 'min'.");
  }
};

template <>
struct Func_Min_ND<std::string> {
  static constexpr bool kUnsupported = true;
  void operator()(std::string*, const std::string*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: string data type is not supported with ScatterND opset 18 when reduction is 'min'.");
  }
};

template <>
struct Func_Min_ND<MLFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(MLFloat16*, const MLFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: MLFloat16 data type is not supported with ScatterND opset 18 when reduction is 'min'.");
  }
};

template <>
struct Func_Min_ND<BFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(BFloat16*, const BFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: BFloat16 data type is not supported with ScatterND opset 18 when reduction is 'min'.");
  }
};

template <class T>
struct Func_Max_ND {
  void operator()(T* a, const T* b, uint64_t element_to_copy) const {
    while (element_to_copy-- > 0) {
      (*a) = (*a) > (*b) ? (*a) : (*b);
      a++;
      b++;
    }
  }
};

template <>
struct Func_Max_ND<bool> {
  static constexpr bool kUnsupported = true;
  void operator()(bool*, const bool*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: bool data type is not supported with ScatterND opset 18 when reduction is 'max'.");
  }
};

template <>
struct Func_Max_ND<std::string> {
  static constexpr bool kUnsupported = true;
  void operator()(std::string*, const std::string*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: string data type is not supported with ScatterND opset 18 when reduction is 'max'.");
  }
};

template <>
struct Func_Max_ND<MLFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(MLFloat16*, const MLFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: MLFloat16 data type is not supported with ScatterND opset 18 when reduction is 'max'.");
  }
};

template <>
struct Func_Max_ND<BFloat16> {
  static constexpr bool kUnsupported = true;
  void operator()(BFloat16*, const BFloat16*, uint64_t) const {
    ORT_NOT_IMPLEMENTED("CPU execution provider: BFloat16 data type is not supported with ScatterND opset 18 when reduction is 'max'.");
  }
};

template <typename TData, typename TFunc>
void ApplySupportedUpdates(const Prepare<TData>& p, concurrency::ThreadPool* tp, bool updates_may_overlap,
                           const TFunc& func) {
  const uint64_t n = p.element_to_copy;
  const size_t num_updates = p.element_offsets.size();

  if (!updates_may_overlap) {
    const double slice_bytes = static_cast<double>(n * sizeof(TData));
    concurrency::ThreadPool::TryParallelFor(
        tp, onnxruntime::narrow<std::ptrdiff_t>(num_updates),
        TensorOpCost{slice_bytes, slice_bytes, static_cast<double>(n)},
        [&](std::ptrdiff_t first, std::ptrdiff_t last) {
          for (std::ptrdiff_t i = first; i < last; ++i) {
            func(p.output_base + p.element_offsets[static_cast<size_t>(i)],
                 p.input_base + static_cast<uint64_t>(i) * n, n);
          }
        });
    return;
  }

  // Slices may repeat, so split each slice's elements across threads instead of splitting the updates.
  // Every output element is then updated by a single thread, in update order.
  constexpr uint64_t kBlockElements = 64;
  const uint64_t num_blocks = (n + kBlockElements - 1) / kBlockElements;
  const double block_bytes = static_cast<double>(num_updates * kBlockElements * sizeof(TData));
  concurrency::ThreadPool::TryParallelFor(
      tp, onnxruntime::narrow<std::ptrdiff_t>(num_blocks),
      TensorOpCost{block_bytes, block_bytes, static_cast<double>(num_updates * kBlockElements)},
      [&](std::ptrdiff_t first, std::ptrdiff_t last) {
        const uint64_t begin = static_cast<uint64_t>(first) * kBlockElements;
        const uint64_t count = std::min(n, static_cast<uint64_t>(last) * kBlockElements) - begin;
        for (size_t i = 0; i < num_updates; ++i) {
          func(p.output_base + p.element_offsets[i] + begin, p.input_base + i * n + begin, count);
        }
      });
}

template <typename TFunc, typename = void>
struct IsUnsupportedFunc : std::false_type {};

template <typename TFunc>
struct IsUnsupportedFunc<TFunc, std::void_t<decltype(TFunc::kUnsupported)>> : std::true_type {};

template <typename TData, typename TFunc>
void ApplyUpdates(const Prepare<TData>& p, concurrency::ThreadPool* tp, bool updates_may_overlap) {
  const TFunc func;
  if constexpr (IsUnsupportedFunc<TFunc>::value) {
    // Throw on the calling thread; the thread pool does not propagate exceptions.
    func(p.output_base, p.input_base, p.element_to_copy);
  } else {
    ApplySupportedUpdates(p, tp, updates_may_overlap, func);
  }
}

template <typename TData>
struct ScatterNDDispatchTarget {
  Status operator()(OpKernelContext* context, concurrency::ThreadPool* tp, ScatterND::Reduction reduction) const {
    Prepare<TData> prepare;
    ORT_RETURN_IF_ERROR(PrepareForCompute(context, tp, prepare));
    if (prepare.element_to_copy == 0 || prepare.element_offsets.empty()) {
      return Status::OK();
    }
    if constexpr (std::is_same_v<TData, std::string>) {
      tp = nullptr;
    }
    // Duplicate indices are allowed with a reduction, and every update targets the whole tensor when the
    // index depth is 0.
    // With reduction 'none', duplicate indices are treated as non-overlapping: the spec leaves the result
    // undefined, but concurrent writes to the same element are a C++ data race and the winning update is
    // nondeterministic. Detecting duplicates or serializing would cost speed, so this is left as-is.
    const bool overlap = prepare.serialize_updates || reduction != ScatterND::Reduction::None;

    switch (reduction) {
      case ScatterND::Reduction::Add:
        ApplyUpdates<TData, Func_Add_ND<TData>>(prepare, tp, overlap);
        break;
      case ScatterND::Reduction::Mul:
        ApplyUpdates<TData, Func_Mul_ND<TData>>(prepare, tp, overlap);
        break;
      case ScatterND::Reduction::Min:
        ApplyUpdates<TData, Func_Min_ND<TData>>(prepare, tp, overlap);
        break;
      case ScatterND::Reduction::Max:
        ApplyUpdates<TData, Func_Max_ND<TData>>(prepare, tp, overlap);
        break;
      default:
        ApplyUpdates<TData, Func_Copy_ND<TData>>(prepare, tp, overlap);
        break;
    }
    return Status::OK();
  }
};

Status ScatterND::Compute(OpKernelContext* context) const {
  concurrency::ThreadPool* tp = context->GetOperatorThreadPool();
  const auto data_type = context->Input<Tensor>(0)->GetElementType();
  utils::MLTypeCallDispatcherFromTypeList<EnabledScatterNDDataTypes> dispatcher{data_type};
  Status status = dispatcher.template InvokeRet<Status, ScatterNDDispatchTarget>(context, tp, this->reduction_);
  return status;
}
}  // namespace onnxruntime
