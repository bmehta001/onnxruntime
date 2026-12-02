// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cuda/cu_inc/common.cuh"
#include "core/providers/cuda/cu_inc/cub.cuh"
#include "core/providers/cuda/shared_inc/fast_divmod.h"

#include "cumsum_impl.h"

#include <type_traits>

namespace onnxruntime {
namespace cuda {

constexpr int kCumSumBlockSize = 256;
constexpr int kCumSumInt64BlockMinWidth = 4;
constexpr int kCumSum32BlockMinWidth = 128;

template <typename T>
__global__ void _CumSumKernel(
    const T* input_data,
    const fast_divmod fast_divmod_input_dim_along_axis,
    const fast_divmod fast_divmod_input_stride_along_axis,
    T* output_data,
    const int64_t output_size,
    const bool exclusive,
    const bool reverse) {
  CALCULATE_ELEMENTWISE_INDEX_OR_EXIT(indices_index, output_size);

  int input_dim_along_axis = fast_divmod_input_dim_along_axis.d_;
  int input_stride_along_axis = fast_divmod_input_stride_along_axis.d_;

  int axis_dim = 0;
  int div = fast_divmod_input_stride_along_axis.div(static_cast<int>(indices_index));
  fast_divmod_input_dim_along_axis.divmod(div, div, axis_dim);

  int start = 0;
  int end = 0;

  if (!reverse && !exclusive) {
    start = 0;
    end = axis_dim;

  } else if (reverse && !exclusive) {
    start = axis_dim;
    end = input_dim_along_axis - 1;

  } else if (!reverse && exclusive) {
    start = 0;
    end = axis_dim - 1;

  } else {  // reverse && exclusive
    start = axis_dim + 1;
    end = input_dim_along_axis - 1;
  }

  // count the number of elements to accumulate the sum
  int count = end - start + 1;
  if (count <= 0) {
    output_data[indices_index] = 0;
    return;
  }

  // adjust start index based on the above identified start dim value along the axis of interest
  int data_index = static_cast<int>(indices_index) + (start - axis_dim) * input_stride_along_axis;
  T sum = 0;

  // keep accumulating values from the start index for 'count' times and skip appropriately
  while (count != 0) {
    sum += input_data[data_index];
    data_index += input_stride_along_axis;
    --count;
  }

  output_data[indices_index] = sum;
}

template <typename T, int BlockSize>
__global__ void _CumSumBlockKernel(
    const T* input_data,
    T* output_data,
    const int width,
    const int inner,
    const bool exclusive,
    const bool reverse) {
  using BlockScan = cub::BlockScan<T, BlockSize>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  __shared__ T running_total;

  const int64_t lane = blockIdx.x;
  const int64_t outer = lane / inner;
  const int64_t inner_index = lane % inner;
  const int tid = threadIdx.x;

  if (tid == 0) {
    running_total = 0;
  }
  __syncthreads();

  for (int64_t tile = 0; tile < width; tile += BlockSize) {
    const int64_t axis_offset = tile + tid;
    const bool is_valid = axis_offset < width;
    const int64_t axis_index = reverse ? width - 1 - axis_offset : axis_offset;
    const int64_t input_index =
        is_valid ? (outer * width + axis_index) * inner + inner_index : 0;
    const T value = is_valid ? input_data[input_index] : T{0};

    T prefix;
    T aggregate;
    if constexpr (std::is_floating_point_v<T>) {
      if (exclusive) {
        BlockScan(temp_storage).ExclusiveSum(value, prefix, aggregate);
      } else {
        BlockScan(temp_storage).InclusiveSum(value, prefix, aggregate);
      }
    } else {
      BlockScan(temp_storage).InclusiveSum(value, prefix, aggregate);
      if (exclusive) {
        prefix -= value;
      }
    }

    if (is_valid) {
      output_data[input_index] = running_total + prefix;
    }
    __syncthreads();
    if (tid == 0) {
      running_total += aggregate;
    }
    __syncthreads();
  }
}

template <typename T>
void CumSumImpl(
    cudaStream_t stream,
    const T* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    T* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse) {
  if (output_size > 0) {
    int blocksPerGrid = static_cast<int>((output_size + GridDim::maxThreadsPerBlock - 1) / GridDim::maxThreadsPerBlock);

    _CumSumKernel<T><<<blocksPerGrid, GridDim::maxThreadsPerBlock, 0, stream>>>(input_data,
                                                                                input_dim_along_axis,
                                                                                input_stride_along_axis,
                                                                                output_data,
                                                                                output_size,
                                                                                exclusive,
                                                                                reverse);
  }
}

template <typename T>
Status CumSumBlockImpl(
    cudaStream_t stream,
    const T* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    T* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse,
    int multiprocessor_count) {
  if (output_size <= 0) {
    return Status::OK();
  }

  const int width = input_dim_along_axis.d_;
  ORT_RETURN_IF_NOT(width > 0, "CumSum scan axis must have positive length when output is non-empty.");
  const int64_t lanes = output_size / width;
  const int inner = input_stride_along_axis.d_;

  // For shorter 32-bit scans, limit the block path to narrow strides or low lane counts.
  const bool use_block_scan = std::is_same_v<T, int64_t>
                                  ? width >= kCumSumInt64BlockMinWidth && lanes <= multiprocessor_count
                                  : width >= kCumSumBlockSize ||
                                        (width >= kCumSum32BlockMinWidth &&
                                         (inner <= 4 || lanes <= multiprocessor_count));
  if (use_block_scan) {
    // Signed integer sums wrap modulo 2^N; use the corresponding unsigned storage type for the scan.
    using ScanType = std::conditional_t<std::is_same_v<T, int64_t>, uint64_t,
                                        std::conditional_t<std::is_same_v<T, int32_t>, uint32_t, T>>;
    _CumSumBlockKernel<ScanType, kCumSumBlockSize><<<static_cast<int>(lanes), kCumSumBlockSize, 0, stream>>>(
        reinterpret_cast<const ScanType*>(input_data),
        reinterpret_cast<ScanType*>(output_data),
        width,
        inner,
        exclusive,
        reverse);
    return CUDA_CALL(cudaGetLastError());
  }

  CumSumImpl(stream, input_data, input_dim_along_axis, input_stride_along_axis, output_data,
             output_size, exclusive, reverse);
  return CUDA_CALL(cudaGetLastError());
}

template Status CumSumBlockImpl<float>(cudaStream_t, const float*, const fast_divmod&, const fast_divmod&,
                                       float*, int64_t, bool, bool, int);
template Status CumSumBlockImpl<int32_t>(cudaStream_t, const int32_t*, const fast_divmod&, const fast_divmod&,
                                         int32_t*, int64_t, bool, bool, int);
template Status CumSumBlockImpl<int64_t>(cudaStream_t, const int64_t*, const fast_divmod&, const fast_divmod&,
                                         int64_t*, int64_t, bool, bool, int);

template void CumSumImpl<int32_t>(
    cudaStream_t stream,
    const int32_t* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    int32_t* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

template void CumSumImpl<int64_t>(
    cudaStream_t stream,
    const int64_t* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    int64_t* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

template void CumSumImpl<uint32_t>(
    cudaStream_t stream,
    const uint32_t* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    uint32_t* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

template void CumSumImpl<uint64_t>(
    cudaStream_t stream,
    const uint64_t* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    uint64_t* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

template void CumSumImpl<float>(
    cudaStream_t stream,
    const float* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    float* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

template void CumSumImpl<double>(
    cudaStream_t stream,
    const double* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    double* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

template void CumSumImpl<half>(
    cudaStream_t stream,
    const half* input_data,
    const fast_divmod& input_dim_along_axis,
    const fast_divmod& input_stride_along_axis,
    half* output_data,
    int64_t output_size,
    bool exclusive,
    bool reverse);

}  // namespace cuda
}  // namespace onnxruntime
