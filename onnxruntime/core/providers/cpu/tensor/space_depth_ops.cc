// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/tensor/space_depth_ops.h"
#include "core/common/eigen_common_wrapper.h"
#include "core/platform/threadpool.h"
#include <array>

namespace onnxruntime {

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    SpaceToDepth,
    1,
    12,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    SpaceToDepth);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    SpaceToDepth,
    13,
    27,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    SpaceToDepth);

ONNX_CPU_OPERATOR_KERNEL(
    SpaceToDepth,
    28,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    SpaceToDepth);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DepthToSpace,
    1, 10,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>()}),
    DepthToSpace);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DepthToSpace,
    11,
    12,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    DepthToSpace);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DepthToSpace,
    13,
    27,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    DepthToSpace);

ONNX_CPU_OPERATOR_KERNEL(
    DepthToSpace,
    28,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    DepthToSpace);

constexpr int IntermediateTensorRank = 6;

template <typename T>
using EigenTensorMap =
    Eigen::TensorMap<
        Eigen::Tensor<T, IntermediateTensorRank, Eigen::RowMajor, Eigen::DenseIndex>,
        Eigen::Aligned>;

template <typename T>
using ConstEigenTensorMap =
    Eigen::TensorMap<
        Eigen::Tensor<const T, IntermediateTensorRank, Eigen::RowMajor, Eigen::DenseIndex>,
        Eigen::Aligned>;

template <typename T>
static void SpaceDepthOpCpuImpl(
    const T* input_data, T* output_data,
    const std::array<Eigen::DenseIndex, IntermediateTensorRank>& permutation,
    const Eigen::DenseIndex batch_size,
    const Eigen::DenseIndex in_dim1, const Eigen::DenseIndex in_dim2, const Eigen::DenseIndex in_dim3,
    const Eigen::DenseIndex in_dim4, const Eigen::DenseIndex in_dim5,
    const Eigen::DenseIndex out_dim1, const Eigen::DenseIndex out_dim2, const Eigen::DenseIndex out_dim3,
    const Eigen::DenseIndex out_dim4, const Eigen::DenseIndex out_dim5) {
  EigenTensorMap<T>(output_data, batch_size, out_dim1, out_dim2, out_dim3, out_dim4, out_dim5) =
      ConstEigenTensorMap<T>(input_data, batch_size, in_dim1, in_dim2, in_dim3, in_dim4, in_dim5).shuffle(permutation);
}

template <typename T>
static void SpaceToDepthCpuImpl(
    const T* input_data, T* output_data, int64_t output_size, int64_t batch, int64_t input_depth,
    int64_t input_height, int64_t input_width, int64_t output_depth, int64_t output_height, int64_t output_width,
    int64_t blocksize, bool is_dcr, concurrency::ThreadPool* tp) {
  constexpr int64_t kMinParallelElements = 1 << 20;
  // The direct row kernel only pays off when parallel work amortizes its per-row indexing.
  if (output_size < kMinParallelElements || concurrency::ThreadPool::DegreeOfParallelism(tp) <= 1) {
    const auto permutation = is_dcr ? std::array<Eigen::DenseIndex, IntermediateTensorRank>{{0, 3, 5, 1, 2, 4}}
                                    : std::array<Eigen::DenseIndex, IntermediateTensorRank>{{0, 1, 3, 5, 2, 4}};
    const auto out_dim1 = onnxruntime::narrow<ptrdiff_t>(is_dcr ? blocksize : input_depth);
    const auto out_dim2 = onnxruntime::narrow<ptrdiff_t>(blocksize);
    const auto out_dim3 = onnxruntime::narrow<ptrdiff_t>(is_dcr ? input_depth : blocksize);
    SpaceDepthOpCpuImpl<T>(input_data, output_data, permutation,
                           onnxruntime::narrow<ptrdiff_t>(batch),
                           onnxruntime::narrow<ptrdiff_t>(input_depth),
                           onnxruntime::narrow<ptrdiff_t>(input_height / blocksize),
                           onnxruntime::narrow<ptrdiff_t>(blocksize),
                           onnxruntime::narrow<ptrdiff_t>(input_width / blocksize),
                           onnxruntime::narrow<ptrdiff_t>(blocksize),
                           out_dim1, out_dim2, out_dim3,
                           onnxruntime::narrow<ptrdiff_t>(input_height / blocksize),
                           onnxruntime::narrow<ptrdiff_t>(input_width / blocksize));
    return;
  }

  const int64_t output_rows = output_size / output_width;
  const int64_t rows_per_batch = output_size / output_width / batch;
  const int64_t block_area = blocksize * blocksize;
  const auto row_bytes = static_cast<double>(output_width) * sizeof(T);
  const TensorOpCost cost{row_bytes, row_bytes, static_cast<double>(output_width)};

  concurrency::ThreadPool::TryParallelFor(
      tp, onnxruntime::narrow<std::ptrdiff_t>(output_rows), cost,
      [&](std::ptrdiff_t first, std::ptrdiff_t last) {
        for (std::ptrdiff_t row = first; row < last; ++row) {
          const int64_t output_row = static_cast<int64_t>(row);
          const int64_t output_channel = (output_row / output_height) % output_depth;
          const int64_t y = output_row % output_height;

          int64_t input_channel;
          int64_t block_index;
          if (is_dcr) {
            input_channel = output_channel % input_depth;
            block_index = output_channel / input_depth;
          } else {
            input_channel = output_channel / block_area;
            block_index = output_channel % block_area;
          }

          const int64_t block_y = block_index / blocksize;
          const int64_t block_x = block_index % blocksize;
          const int64_t batch_index = output_row / rows_per_batch;
          const int64_t input_y = y * blocksize + block_y;
          const int64_t source_row =
              ((batch_index * input_depth + input_channel) * input_height + input_y) * input_width + block_x;
          T* destination = output_data + output_row * output_width;

          for (int64_t x = 0; x < output_width; ++x) {
            destination[x] = input_data[source_row + x * blocksize];
          }
        }
      });
}

template <typename T>
static void DepthToSpaceCpuImpl(const T* input_data, T* output_data,
                                int64_t batch_size, int64_t input_depth, int64_t input_height, int64_t input_width,
                                int64_t output_depth, int64_t output_height, int64_t output_width,
                                int64_t blocksize, bool is_dcr, concurrency::ThreadPool* tp) {
  const int64_t input_plane_size = input_height * input_width;
  const int64_t output_rows = batch_size * output_depth * output_height;
  const auto row_bytes = static_cast<double>(output_width) * sizeof(T);
  const TensorOpCost cost{row_bytes, row_bytes, static_cast<double>(output_width)};

  concurrency::ThreadPool::TryParallelFor(
      tp, onnxruntime::narrow<std::ptrdiff_t>(output_rows), cost,
      [&](std::ptrdiff_t first, std::ptrdiff_t last) {
        for (std::ptrdiff_t row = first; row < last; ++row) {
          const int64_t output_row = static_cast<int64_t>(row);
          const int64_t batch = output_row / (output_depth * output_height);
          const int64_t channel = (output_row / output_height) % output_depth;
          const int64_t y = output_row % output_height;
          const int64_t input_y = y / blocksize;
          const int64_t block_y = y % blocksize;
          const int64_t input_channel = is_dcr
                                            ? (block_y * blocksize) * output_depth + channel
                                            : (channel * blocksize + block_y) * blocksize;
          const int64_t channel_stride = is_dcr ? output_depth : 1;
          const int64_t source_row =
              ((batch * input_depth + input_channel) * input_height + input_y) * input_width;
          T* destination = output_data + output_row * output_width;

          for (int64_t x = 0; x < input_width; ++x) {
            const int64_t source = source_row + x;
            const int64_t destination_x = x * blocksize;
            for (int64_t block_x = 0; block_x < blocksize; ++block_x) {
              destination[destination_x + block_x] =
                  input_data[source + block_x * channel_stride * input_plane_size];
            }
          }
        }
      });
}

Status SpaceToDepth::Compute(OpKernelContext* context) const {
  const auto* tensor_pointer = context->Input<Tensor>(0);
  if (tensor_pointer == nullptr) return Status(common::ONNXRUNTIME, common::FAIL, "input count mismatch");
  const Tensor& input = *tensor_pointer;

  int64_t batch = -1;

  int64_t input_depth = -1;
  int64_t input_height = -1;
  int64_t input_width = -1;

  int64_t output_depth = -1;
  int64_t output_height = -1;
  int64_t output_width = -1;

  ORT_RETURN_IF_ERROR(InputValidationsAndOutputDimsCalc(input,
                                                        batch,
                                                        input_depth, input_height, input_width,
                                                        output_depth, output_height, output_width,
                                                        true));

  Tensor& output = *context->Output(0, {batch, output_depth, output_height, output_width});
  const int64_t output_size = output.Shape().Size();
  if (output_size == 0) {
    return Status::OK();
  }
  auto* tp = context->GetOperatorThreadPool();

  if (input.IsDataType<float>()) {
    SpaceToDepthCpuImpl<float>(input.Data<float>(), output.MutableData<float>(), output_size, batch,
                               input_depth, input_height, input_width, output_depth, output_height,
                               output_width, blocksize_, is_dcr_, tp);
  } else if (input.IsDataType<double>()) {
    SpaceToDepthCpuImpl<double>(input.Data<double>(), output.MutableData<double>(), output_size, batch,
                                input_depth, input_height, input_width, output_depth, output_height,
                                output_width, blocksize_, is_dcr_, tp);
  } else if (input.IsDataType<uint8_t>() || input.IsDataType<int8_t>()) {
    // uint8_t and int8_t share a single implementation: the op only moves 8-bit
    // elements around, so the signedness of the data does not matter.
    SpaceToDepthCpuImpl<uint8_t>(static_cast<const uint8_t*>(input.DataRaw()),
                                 static_cast<uint8_t*>(output.MutableDataRaw()), output_size, batch,
                                 input_depth, input_height, input_width, output_depth, output_height,
                                 output_width, blocksize_, is_dcr_, tp);
  } else {
    // user will not see this as the kernel doesn't claim support for types other than float, double, uint8_t and int8_t
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unsupported input type in SpaceToDepth op: ", input.DataType());
  }

  return Status::OK();
}

Status DepthToSpace::Compute(OpKernelContext* context) const {
  const auto* tensor_pointer = context->Input<Tensor>(0);
  if (tensor_pointer == nullptr) return Status(common::ONNXRUNTIME, common::FAIL, "input count mismatch");
  const Tensor& input = *tensor_pointer;

  int64_t batch = -1;

  int64_t input_depth = -1;
  int64_t input_height = -1;
  int64_t input_width = -1;

  int64_t output_depth = -1;
  int64_t output_height = -1;
  int64_t output_width = -1;

  ORT_RETURN_IF_ERROR(InputValidationsAndOutputDimsCalc(input,
                                                        batch,
                                                        input_depth, input_height, input_width,
                                                        output_depth, output_height, output_width,
                                                        false));

  Tensor& output = *context->Output(0, {batch, output_depth, output_height, output_width});
  if (output.Shape().Size() == 0) {
    return Status::OK();
  }

  auto* tp = context->GetOperatorThreadPool();

  if (input.IsDataType<float>()) {
    DepthToSpaceCpuImpl<float>(input.Data<float>(), output.MutableData<float>(), batch, input_depth,
                               input_height, input_width, output_depth, output_height, output_width,
                               blocksize_, is_dcr_, tp);
  } else if (input.IsDataType<double>()) {
    DepthToSpaceCpuImpl<double>(input.Data<double>(), output.MutableData<double>(), batch, input_depth,
                                input_height, input_width, output_depth, output_height, output_width,
                                blocksize_, is_dcr_, tp);
  } else if (input.IsDataType<uint8_t>() || input.IsDataType<int8_t>()) {
    // uint8_t and int8_t share a single implementation: the op only moves 8-bit
    // elements around, so the signedness of the data does not matter.
    DepthToSpaceCpuImpl<uint8_t>(static_cast<const uint8_t*>(input.DataRaw()),
                                 static_cast<uint8_t*>(output.MutableDataRaw()), batch, input_depth,
                                 input_height, input_width, output_depth, output_height, output_width,
                                 blocksize_, is_dcr_, tp);
  } else {
    // user will not see this as the kernel doesn't claim support for types other than float, double, uint8_t and int8_t
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unsupported input type in DepthToSpace op: ", input.DataType());
  }

  return Status::OK();
}

}  // namespace onnxruntime
