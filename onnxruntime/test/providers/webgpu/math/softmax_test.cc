// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

#ifdef USE_WEBGPU
TEST(SoftmaxOperator, webgpu_nan) {
  OpTester test("Softmax", 13);  // axis default is -1

  std::vector<float> x_vals = {-INFINITY, -INFINITY, -INFINITY};
  std::vector<float> expected_result = {0.0f, 0.0f, 0.0f};
  std::vector<int64_t> dimensions = {1, 3};

  test.AddInput<float>("X", dimensions, x_vals);
  test.AddOutput<float>("Y", dimensions, expected_result);

  // explicitly disable for EPs that do not handle NaN
  test.Run(OpTester::ExpectResult::kExpectSuccess, "",
           {kCpuExecutionProvider, kCoreMLExecutionProvider, kDmlExecutionProvider});
}

TEST(SoftmaxOperator, webgpu_strided_axis) {
  OpTester test("Softmax", 13);
  test.AddAttribute<int64_t>("axis", 1);

  constexpr int outer_size = 2;
  constexpr int axis_size = 3;
  constexpr int inner_size = 64;
  std::vector<float> input(outer_size * axis_size * inner_size);
  for (int outer = 0; outer < outer_size; outer++) {
    for (int axis = 0; axis < axis_size; axis++) {
      std::fill_n(input.begin() + (outer * axis_size + axis) * inner_size, inner_size,
                  static_cast<float>(axis));
    }
  }

  const float exp1 = std::exp(1.0f);
  const float exp2 = std::exp(2.0f);
  const float denom = 1.0f + exp1 + exp2;
  const std::vector<float> axis_values = {1.0f / denom, exp1 / denom, exp2 / denom};
  std::vector<float> expected(input.size());
  for (int outer = 0; outer < outer_size; outer++) {
    for (int axis = 0; axis < axis_size; axis++) {
      std::fill_n(expected.begin() + (outer * axis_size + axis) * inner_size, inner_size,
                  axis_values[axis]);
    }
  }

  test.AddInput<float>("X", {outer_size, axis_size, inner_size}, input);
  test.AddOutput<float>("Y", {outer_size, axis_size, inner_size}, expected);

  auto webgpu_ep = DefaultWebGpuExecutionProvider();
  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU EP not available";
  }
  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(std::move(webgpu_ep));
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}
#endif

}  // namespace test
}  // namespace onnxruntime
