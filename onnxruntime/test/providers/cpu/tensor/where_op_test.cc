// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"

#include <cstring>
#include <limits>
#include <memory>

#include <gsl/gsl>

#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

namespace {
constexpr char kOpName[] = "Where";
constexpr int kOpVersion = 9;

template <typename TDest, typename TSrc>
std::vector<TDest> CastVector(const std::vector<TSrc>& source) {
  std::vector<TDest> target{};
  target.reserve(source.size());
  std::transform(source.begin(), source.end(), std::back_inserter(target),
                 [](TSrc n) { return static_cast<TDest>(n); });
  return target;
}

template <typename TNumeric>
void WhereBasicNumericTest(int op_version = kOpVersion, bool require_cpu = false) {
  OpTester test{kOpName, op_version};

  const std::vector<int64_t> dims{2, 2};

  test.AddInput<bool>("condition", dims,
                      {false, true, true, false});
  test.AddInput<TNumeric>("X", dims,
                          CastVector<TNumeric, int>({1, 2, 3, 4}));
  test.AddInput<TNumeric>("Y", dims,
                          CastVector<TNumeric, int>({5, 6, 7, 8}));

  test.AddOutput<TNumeric>("output", dims,
                           CastVector<TNumeric, int>({5, 2, 3, 8}));

  if (require_cpu) {
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCpuExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  } else {
    test.Run();
  }
}

template <typename T>
void WhereBroadcastTest(const T& x_value, const T& y_value) {
  auto condition_values = {true, false, true};  // std::initializer_list<bool> for OpTester::AddInput<bool>()
  const std::vector<T> X_values(3, x_value);
  const std::vector<T> Y_values(3, y_value);

  {
    OpTester test{kOpName, kOpVersion};

    test.AddInput<bool>("condition", {1, 1, 3}, condition_values);
    test.AddInput<T>("X", {1, 3, 1}, X_values);
    test.AddInput<T>("Y", {3, 1, 1}, Y_values);

    std::vector<T> result{};
    result.reserve(3 * 3 * 3);
    for (int i = 0; i < 3 * 3; ++i) {
      result.insert(result.end(), {x_value, y_value, x_value});
    }
    test.AddOutput<T>("output", {3, 3, 3}, result);

#if defined(OPENVINO_CONFIG_GPU)
    test.Run(OpTester::ExpectResult::kExpectSuccess, "",
             {kOpenVINOExecutionProvider});  // OpenVINO: Disabled due to failure for GPU
#else
    test.Run();
#endif
  }

  {
    OpTester test{kOpName, kOpVersion};

    test.AddInput<bool>("condition", {3, 1, 1}, condition_values);
    test.AddInput<T>("X", {1, 1, 3}, X_values);
    test.AddInput<T>("Y", {1, 3, 1}, Y_values);

    std::vector<T> result{};
    result.reserve(3 * 3 * 3);
    for (int i = 0; i < 3; ++i) {
      result.insert(
          result.end(), 3 * 3,
          gsl::make_span(condition_values.begin(), condition_values.size())[i] ? x_value : y_value);
    }
    test.AddOutput<T>("output", {3, 3, 3}, result);

#if defined(OPENVINO_CONFIG_GPU)
    test.Run(OpTester::ExpectResult::kExpectSuccess, "",
             {kOpenVINOExecutionProvider});  // OpenVINO: Disabled due to failure for GPU
#else
    test.Run();
#endif
  }
}
}  // namespace

TEST(WhereOpTest, BasicNumeric) {
  WhereBasicNumericTest<float>();
  WhereBasicNumericTest<double>();
}

TEST(WhereOpTest, AdditionalNumericTypes) {
  for (int op_version : {9, 16}) {
    SCOPED_TRACE(op_version);
    WhereBasicNumericTest<int8_t>(op_version, true);
    WhereBasicNumericTest<uint32_t>(op_version, true);
  }
}

TEST(WhereOpTest, BasicString) {
  OpTester test{kOpName, kOpVersion};

  test.AddInput<bool>("condition", {2}, {false, true});
  const std::vector<std::string> X{"small0", "small1"};
  test.AddInput<std::string>("X", {2}, X);
  const std::vector<std::string> Y{std::string(1024, 'a'), std::string(1024, 'b')};
  test.AddInput<std::string>("Y", {2}, Y);

  test.AddOutput<std::string>("output", {2}, {Y[0], X[1]});

  test.Run();
}

TEST(WhereOpTest, PreserveSelectedBits) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (int version : {9, 16}) {
    OpTester test{kOpName, version};
    test.AddInput<bool>("condition", {6}, {true, false, true, false, true, false});
    test.AddInput<float>("X", {6}, {-0.0f, nan, nan, 7.0f, 0.0f, nan});
    test.AddInput<float>("Y", {6}, {nan, -0.0f, 3.0f, nan, nan, 0.0f});
    const std::vector<float> expected{-0.0f, -0.0f, nan, nan, 0.0f, 0.0f};
    test.AddOutput<float>("output", {6}, expected);
    test.SetCustomOutputVerifier([expected](const std::vector<OrtValue>& fetches, const std::string&) {
      ASSERT_EQ(fetches.size(), 1u);
      EXPECT_EQ(std::memcmp(fetches[0].Get<Tensor>().Data<float>(), expected.data(),
                            expected.size() * sizeof(float)),
                0);
    });
    test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
  }
}

TEST(WhereOpTest, ParallelBroadcastSpans) {
  constexpr int64_t rows = 67;
  constexpr int64_t width = 1031;
  std::vector<float> x(width);
  std::vector<float> y(rows);
  for (int64_t j = 0; j < width; ++j) {
    x[j] = static_cast<float>(j);
  }
  for (int64_t i = 0; i < rows; ++i) {
    y[i] = -static_cast<float>(i);
  }
  for (int threads : {1, 4}) {
    for (bool scalar_condition : {false, true}) {
      for (bool scalar_x : {false, true}) {
        for (bool scalar_y : {false, true}) {
          SCOPED_TRACE(MakeString(threads, " ", scalar_condition, " ", scalar_x, " ", scalar_y));
          // A full-size condition also fixes the output shape when X or Y is scalar.
          const std::vector<int64_t> c_shape = scalar_condition ? std::vector<int64_t>{rows, 1}
                                                                : std::vector<int64_t>{rows, width};
          const size_t condition_size = scalar_condition ? rows : rows * width;
          auto condition = std::make_unique<bool[]>(condition_size);
          for (size_t i = 0; i < condition_size; ++i) {
            condition[i] = i % 3 != 0;
          }
          const bool single_column = scalar_condition && scalar_x;
          const int64_t output_width = single_column ? 1 : width;
          std::vector<float> expected(rows * output_width);
          for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = 0; j < output_width; ++j) {
              expected[i * output_width + j] = condition[scalar_condition ? i : i * width + j]
                                                   ? x[scalar_x ? 0 : j]
                                                   : y[scalar_y ? 0 : i];
            }
          }
          OpTester test{kOpName, 16};
          test.AddInput<bool>("condition", c_shape, condition.get(), condition_size);
          test.AddInput<float>("X", scalar_x ? std::vector<int64_t>{} : std::vector<int64_t>{1, width},
                               scalar_x ? std::vector<float>{x[0]} : x);
          test.AddInput<float>("Y", scalar_y ? std::vector<int64_t>{} : std::vector<int64_t>{rows, 1},
                               scalar_y ? std::vector<float>{y[0]} : y);
          test.AddOutput<float>("output", {rows, output_width}, expected);
          SessionOptions options;
          options.intra_op_param.thread_pool_size = threads;
          test.Config(options).ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
        }
      }
    }
  }
}

TEST(WhereOpTest, BroadcastPreservesSelectedBits) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  OpTester test{kOpName, 16};
  test.AddInput<bool>("condition", {2, 1}, {true, false});
  test.AddInput<float>("X", {1, 3}, {-0.0f, nan, 0.0f});
  test.AddInput<float>("Y", {}, {-0.0f});
  const std::vector<float> expected{-0.0f, nan, 0.0f, -0.0f, -0.0f, -0.0f};
  test.AddOutput<float>("output", {2, 3}, expected);
  test.SetCustomOutputVerifier([expected](const std::vector<OrtValue>& fetches, const std::string&) {
    ASSERT_EQ(fetches.size(), 1u);
    EXPECT_EQ(std::memcmp(fetches[0].Get<Tensor>().Data<float>(), expected.data(),
                          expected.size() * sizeof(float)),
              0);
  });
  test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
}

TEST(WhereOpTest, ScalarConditionAndEmptyString) {
  for (bool condition : {false, true}) {
    OpTester test{kOpName, 16};
    test.AddInput<bool>("condition", {}, {condition});
    test.AddInput<std::string>("X", {1, 3}, {"", "x", ""});
    test.AddInput<std::string>("Y", {2, 1}, {"y", ""});
    test.AddOutput<std::string>("output", {2, 3},
                                condition ? std::vector<std::string>{"", "x", "", "", "x", ""}
                                          : std::vector<std::string>{"y", "y", "y", "", "", ""});
    test.ConfigEp(DefaultCpuExecutionProvider()).RunWithConfig();
  }
}

TEST(WhereOpTest, Broadcast) {
  WhereBroadcastTest<float>(1.0f, 0.0f);
  WhereBroadcastTest<double>(1.0f, 0.0f);
  WhereBroadcastTest<std::string>("true", "false");
}

TEST(WhereOpTest, BroadcastDimWithZero) {
  // test where broadcast is possible, and dim of 0 should be selected
  OpTester test{kOpName, kOpVersion};

  test.AddInput<bool>("condition", {3}, {true, false, true});
  test.AddInput<int64_t>("X", {1, 3}, {1, 2, 3});
  test.AddInput<int64_t>("Y", {0, 1}, {});

  test.AddOutput<int64_t>("output", {0, 3}, {});

  test.Run();
}

TEST(WhereOpTest, BroadcastWithScalar) {
  OpTester test{kOpName, kOpVersion};

  test.AddInput<bool>("condition", {3}, {true, false, true});
  test.AddInput<int64_t>("X", {1, 3}, {1, 2, 3});
  test.AddInput<int64_t>("Y", {}, {1});

  test.AddOutput<int64_t>("output", {1, 3}, {1, 1, 3});

  test.Run();
}

}  // namespace test
}  // namespace onnxruntime
