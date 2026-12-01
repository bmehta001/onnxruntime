// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cuda/tensor/scatter_nd_impl.h"
#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/atomic/common.cuh"
#include "core/providers/cuda/shared_inc/fast_divmod.h"

#include <limits>

namespace onnxruntime {
namespace cuda {

// Clamp out-of-range indices instead of failing: throwing in the CUDA EP is hard, and other frameworks
// take the same approach for out-of-bound indices in their GPU backends.
__device__ __forceinline__ int64_t ComputeScatterNDOffset(
    const size_t index_id,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    const ElementCountsAndInputDimsSpanOrGpu& element_counts_and_input_dims) {
  int64_t data_offset = 0;
  const int64_t* index_ptr = indices_data + last_index_dimension * index_id;
  for (int64_t i = 0; i < last_index_dimension; ++i) {
    int64_t index = index_ptr[i];
    const int64_t element_count_dim = element_counts_and_input_dims.gpu_ptr == nullptr
                                          ? element_counts_and_input_dims.stack_ptr[i]
                                          : element_counts_and_input_dims.gpu_ptr[i];
    const int64_t dim_value = element_counts_and_input_dims.gpu_ptr == nullptr
                                  ? element_counts_and_input_dims.stack_ptr[i + last_index_dimension]
                                  : element_counts_and_input_dims.gpu_ptr[i + last_index_dimension];
    if (index >= 0) {
      if (index >= dim_value) {
        index = dim_value - 1;
      }
    } else {
      if (index < -dim_value) {
        index = 0;
      } else {
        index += dim_value;
      }
    }
    data_offset += index * element_count_dim;
  }
  return data_offset;
}

template <class T>
struct FuncAssign {
  __device__ __inline__ void operator()(T* start_addr, T value) const {
    *start_addr = value;
  }
};

// One thread per updated element, so large slices are spread across threads instead of being copied
// serially by the thread that owns the index.
// With reduction 'none' and duplicate indices, several threads store to the same element and the winning
// update is nondeterministic (as in the previous per-index kernel). The spec leaves this case undefined, and
// enforcing an order would cost speed.
template <typename T, typename TFunc>
__global__ void _ScatterNDElementKernel(
    T* output_data,
    const CUDA_LONG num_elements,
    const fast_divmod slice_div,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    ElementCountsAndInputDimsSpanOrGpu element_counts_and_input_dims,
    const T* updates_data,
    const TFunc func) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, num_elements);
  int index_id, slice_offset;
  slice_div.divmod(id, index_id, slice_offset);
  const int64_t data_offset = ComputeScatterNDOffset(index_id, indices_data, last_index_dimension,
                                                     element_counts_and_input_dims);
  func(output_data + data_offset + slice_offset, updates_data[id]);
}

template <typename T, typename TFunc>
bool TryLaunchScatterNDElementKernel(
    cudaStream_t stream,
    T* output_data,
    const size_t num_indices,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    const ElementCountsAndInputDimsSpanOrGpu& element_counts_and_input_dims,
    const T* updates_data,
    const size_t num_updates_elements,
    const TFunc& func) {
  constexpr size_t kMaxElements = static_cast<size_t>(std::numeric_limits<CUDA_LONG>::max());
  if (num_updates_elements == 0 || num_updates_elements > kMaxElements ||
      num_indices > kMaxElements / num_updates_elements) {
    return false;
  }
  const CUDA_LONG num_elements = static_cast<CUDA_LONG>(num_indices * num_updates_elements);
  const int blocks_per_grid = CeilDiv(num_elements, GridDim::maxThreadsPerBlock);
  _ScatterNDElementKernel<<<blocks_per_grid, GridDim::maxThreadsPerBlock, 0, stream>>>(
      output_data, num_elements, fast_divmod(static_cast<int>(num_updates_elements)), indices_data,
      last_index_dimension, element_counts_and_input_dims, updates_data, func);
  return true;
}

template <class T>
struct FuncAdd {
  __device__ __inline__ void operator()(T* start_addr, T value) const {
    atomic_add(start_addr, value);
  }
};

template <class T>
struct FuncMul {
  __device__ __inline__ void operator()(T* start_addr, T value) const {
    atomic_mul(start_addr, value);
  }
};

template <class T>
struct FuncMax {
  __device__ __inline__ void operator()(T* start_addr, T value) const {
    atomic_max(start_addr, value);
  }
};

template <class T>
struct FuncMin {
  __device__ __inline__ void operator()(T* start_addr, T value) const {
    atomic_min(start_addr, value);
  }
};

template <typename T>
__global__ void _ScatterNDKernel(
    T* output_data,
    const size_t num_indices,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    ElementCountsAndInputDimsSpanOrGpu element_counts_and_input_dims,
    const T* updates_data,
    const size_t num_updates_elements) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, num_indices);

  const int64_t data_offset = ComputeScatterNDOffset(id, indices_data, last_index_dimension,
                                                     element_counts_and_input_dims);

  const T* updates_data_base = updates_data + num_updates_elements * id;
  T* output_data_base = output_data + data_offset;

  for (size_t i = 0; i < num_updates_elements; ++i) {
    output_data_base[i] = updates_data_base[i];
  }
}

Status ScatterNDImpl(
    cudaStream_t stream,
    void* output_data,
    const size_t element_size,
    const size_t num_indices,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    const ElementCountsAndInputDimsSpanOrGpu& element_counts_and_input_dims,
    const void* updates_data,
    const size_t num_updates_elements) {
  if (num_indices == 0)
    return Status::OK();

  // Fallback for very large inputs: parallelize on number of indices
  int blocksPerGrid = static_cast<int>(ceil(static_cast<float>(num_indices) / GridDim::maxThreadsPerBlock));

  switch (element_size) {
    case sizeof(int8_t):
      if (TryLaunchScatterNDElementKernel(stream, reinterpret_cast<int8_t*>(output_data), num_indices, indices_data,
                                          last_index_dimension, element_counts_and_input_dims,
                                          reinterpret_cast<const int8_t*>(updates_data), num_updates_elements,
                                          FuncAssign<int8_t>())) {
        break;
      }
      _ScatterNDKernel<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          reinterpret_cast<int8_t*>(output_data),
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          reinterpret_cast<const int8_t*>(updates_data),
          num_updates_elements);
      break;

    case sizeof(int16_t):
      if (TryLaunchScatterNDElementKernel(stream, reinterpret_cast<int16_t*>(output_data), num_indices, indices_data,
                                          last_index_dimension, element_counts_and_input_dims,
                                          reinterpret_cast<const int16_t*>(updates_data), num_updates_elements,
                                          FuncAssign<int16_t>())) {
        break;
      }
      _ScatterNDKernel<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          reinterpret_cast<int16_t*>(output_data),
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          reinterpret_cast<const int16_t*>(updates_data),
          num_updates_elements);
      break;

    case sizeof(int32_t):
      if (TryLaunchScatterNDElementKernel(stream, reinterpret_cast<int32_t*>(output_data), num_indices, indices_data,
                                          last_index_dimension, element_counts_and_input_dims,
                                          reinterpret_cast<const int32_t*>(updates_data), num_updates_elements,
                                          FuncAssign<int32_t>())) {
        break;
      }
      _ScatterNDKernel<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          reinterpret_cast<int32_t*>(output_data),
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          reinterpret_cast<const int32_t*>(updates_data),
          num_updates_elements);
      break;

    case sizeof(int64_t):
      if (TryLaunchScatterNDElementKernel(stream, reinterpret_cast<int64_t*>(output_data), num_indices, indices_data,
                                          last_index_dimension, element_counts_and_input_dims,
                                          reinterpret_cast<const int64_t*>(updates_data), num_updates_elements,
                                          FuncAssign<int64_t>())) {
        break;
      }
      _ScatterNDKernel<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          reinterpret_cast<int64_t*>(output_data),
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          reinterpret_cast<const int64_t*>(updates_data),
          num_updates_elements);
      break;

    default:
      // Shouldn't hit this
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Type not supported for ScatterND operator");
  }

  return Status::OK();
}

template <typename T, typename TFunc>
__global__ void _ScatterNDKernelReduction(
    T* output_data,
    const size_t num_indices,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    ElementCountsAndInputDimsSpanOrGpu element_counts_and_input_dims,
    const T* updates_data,
    const size_t num_updates_elements,
    const TFunc func) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(id, num_indices);

  const int64_t data_offset = ComputeScatterNDOffset(id, indices_data, last_index_dimension,
                                                     element_counts_and_input_dims);

  const T* updates_data_base = updates_data + num_updates_elements * id;
  T* output_data_base = output_data + data_offset;

  for (size_t i = 0; i < num_updates_elements; ++i) {
    func(output_data_base + i, updates_data_base[i]);
  }
}

template <typename T>
Status _ScatterNDType(
    cudaStream_t stream,
    T* output_data,
    const size_t num_indices,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    const ElementCountsAndInputDimsSpanOrGpu& element_counts_and_input_dims,
    const T* updates_data,
    const size_t num_updates_elements,
    ScatterNDReduction reduction) {
  // Fallback for very large inputs: parallelize on number of indices
  int blocksPerGrid = static_cast<int>(ceil(static_cast<float>(num_indices) / GridDim::maxThreadsPerBlock));

  switch (reduction) {
    case ScatterNDReduction::Add:
      if (TryLaunchScatterNDElementKernel(stream, output_data, num_indices, indices_data, last_index_dimension,
                                          element_counts_and_input_dims, updates_data, num_updates_elements,
                                          FuncAdd<T>())) {
        break;
      }
      _ScatterNDKernelReduction<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          output_data,
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          updates_data,
          num_updates_elements,
          FuncAdd<T>());
      break;
    case ScatterNDReduction::Mul:
      if (TryLaunchScatterNDElementKernel(stream, output_data, num_indices, indices_data, last_index_dimension,
                                          element_counts_and_input_dims, updates_data, num_updates_elements,
                                          FuncMul<T>())) {
        break;
      }
      _ScatterNDKernelReduction<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          output_data,
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          updates_data,
          num_updates_elements,
          FuncMul<T>());
      break;
    case ScatterNDReduction::Min:
      if (TryLaunchScatterNDElementKernel(stream, output_data, num_indices, indices_data, last_index_dimension,
                                          element_counts_and_input_dims, updates_data, num_updates_elements,
                                          FuncMin<T>())) {
        break;
      }
      _ScatterNDKernelReduction<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          output_data,
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          updates_data,
          num_updates_elements,
          FuncMin<T>());
      break;
    case ScatterNDReduction::Max:
      if (TryLaunchScatterNDElementKernel(stream, output_data, num_indices, indices_data, last_index_dimension,
                                          element_counts_and_input_dims, updates_data, num_updates_elements,
                                          FuncMax<T>())) {
        break;
      }
      _ScatterNDKernelReduction<<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(
          output_data,
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          updates_data,
          num_updates_elements,
          FuncMax<T>());
      break;
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Reduction ", static_cast<int>(reduction), " not implemented for ScatterND operator.");
  }

  return Status::OK();
}

Status ScatterNDImplReduction(
    cudaStream_t stream,
    void* output_data,
    const int32_t element_type,
    const size_t num_indices,
    const int64_t* indices_data,
    const int64_t last_index_dimension,
    const ElementCountsAndInputDimsSpanOrGpu& element_counts_and_input_dims,
    const void* updates_data,
    const size_t num_updates_elements,
    ScatterNDReduction reduction) {
  if (num_indices == 0)
    return Status::OK();

  switch (element_type) {
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
      return _ScatterNDType<float>(
          stream,
          reinterpret_cast<float*>(output_data),
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          reinterpret_cast<const float*>(updates_data),
          num_updates_elements,
          reduction);
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
      return _ScatterNDType<half>(
          stream,
          reinterpret_cast<half*>(output_data),
          num_indices,
          indices_data,
          last_index_dimension,
          element_counts_and_input_dims,
          reinterpret_cast<const half*>(updates_data),
          num_updates_elements,
          reduction);
    default:
      return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "element_type ", static_cast<int>(element_type), " not implemented for ScatterND operator.");
  }
}

}  // namespace cuda
}  // namespace onnxruntime
