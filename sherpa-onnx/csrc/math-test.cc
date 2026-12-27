// sherpa-onnx/csrc/math-test.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/math.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(Transpose, Case1) {
  // 0 1 2
  // 3 4 5
  std::vector<float> in = {0, 1, 2, 3, 4, 5};
  std::vector<float> out = Transpose(in.data(), 2, 3);

  // 0 3
  // 1 4
  // 2 5
  std::vector<float> expected_out = {0, 3, 1, 4, 2, 5};
  EXPECT_EQ(out, expected_out);
}

TEST(Transpose, Case2) {
  // 0 1
  // 2 3
  // 4 5
  std::vector<float> in = {0, 1, 2, 3, 4, 5};
  std::vector<float> out = Transpose(in.data(), 3, 2);

  // 0 2 4
  // 1 3 5
  std::vector<float> expected_out = {0, 2, 4, 1, 3, 5};
  EXPECT_EQ(out, expected_out);
}

TEST(Softmax, Case1) {
  std::vector<float> in = {1.0f, 2.0f, 3.0f};
  Softmax(in.data(), static_cast<int32_t>(in.size()));

  float sum = 0.0f;
  for (float v : in) sum += v;
  EXPECT_NEAR(sum, 1.0f, 1e-6f);
  EXPECT_LT(in[0], in[1]);
  EXPECT_LT(in[1], in[2]);
}

TEST(Softmax, Case2LargeLogits) {
  std::vector<float> in = {1000.0f, 999.0f, 998.0f};
  Softmax(in.data(), static_cast<int32_t>(in.size()));

  float sum = 0.0f;
  for (float v : in) {
    EXPECT_FALSE(std::isnan(v));
    EXPECT_FALSE(std::isinf(v));
    sum += v;
  }
  EXPECT_NEAR(sum, 1.0f, 1e-6f);
  EXPECT_GT(in[0], in[1]);
  EXPECT_GT(in[1], in[2]);
}

TEST(Softmax, Case3Batched) {
  std::vector<float> in = {1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f};
  Softmax(in.data(), 3, 2);

  float row0 = in[0] + in[1] + in[2];
  float row1 = in[3] + in[4] + in[5];
  EXPECT_NEAR(row0, 1.0f, 1e-6f);
  EXPECT_NEAR(row1, 1.0f, 1e-6f);
  // Uniform input -> uniform output.
  EXPECT_NEAR(in[3], 1.0f / 3.0f, 1e-6f);
  EXPECT_NEAR(in[4], 1.0f / 3.0f, 1e-6f);
  EXPECT_NEAR(in[5], 1.0f / 3.0f, 1e-6f);
}

TEST(Softmax, Case4InvalidInput1D) {
  float stub = 0.0f;
  EXPECT_FALSE(Softmax<float>(nullptr, 3));
  EXPECT_FALSE(Softmax(&stub, 0));
  EXPECT_FALSE(Softmax(&stub, -1));
}

TEST(Softmax, Case5InvalidInput2D) {
  float stub = 0.0f;
  EXPECT_FALSE(Softmax<float>(nullptr, 3, 2));
  EXPECT_FALSE(Softmax(&stub, 0, 2));
  EXPECT_FALSE(Softmax(&stub, 3, 0));
  EXPECT_FALSE(Softmax(&stub, -1, 2));
  EXPECT_FALSE(Softmax(&stub, 3, -1));
}

TEST(ScaleAdd, Case1) {
  std::vector<float> src = {1, 2, 3};
  float scale = 10;
  std::vector<float> in_out = {5, 6, 0};
  ScaleAdd(src.data(), scale, src.size(), in_out.data());

  std::vector<float> expected = {10 + 5, 20 + 6, 30 + 0};
  EXPECT_EQ(in_out, expected);
}

TEST(Scale, Case1) {
  std::vector<float> src = {1, 2, 3};
  float scale = 10;
  std::vector<float> in_out = {5, 6, 0};
  Scale(src.data(), scale, src.size(), in_out.data());

  std::vector<float> expected = {10, 20, 30};
  EXPECT_EQ(in_out, expected);
}

TEST(Scale, Case2InPlace) {
  std::vector<float> src = {1, 2, 3};
  float scale = 10;
  Scale(src.data(), scale, src.size(), src.data());

  std::vector<float> expected = {10, 20, 30};
  EXPECT_EQ(src, expected);
}

/*

import numpy as np

def compute_mean_and_inv_std(p: np.ndarray):
    mean = p.mean(axis=0)
    var = np.maximum((p**2).mean(axis=0) - mean**2, 0.0)
    std = np.sqrt(var)
    inv_std = 1.0 / (std + 1e-5)
    return mean.astype(np.float32), inv_std.astype(np.float32)

def dump_cpp_vector(name: str, arr: np.ndarray):
    flat = arr.flatten()
    print(f"std::vector<float> {name} = {{")
    line = ""
    for i, v in enumerate(flat):
        line += f"{v:.8f}f, "
        if (i + 1) % 8 == 0:
            print("  " + line)
            line = ""
    if line:
        print("  " + line)
    print("};\n")

np.random.seed(42)
num_rows, num_cols = 4, 6
x = np.random.randn(num_rows, num_cols).astype(np.float32)

mean, inv_std = compute_mean_and_inv_std(x)

dump_cpp_vector("x", x)
dump_cpp_vector("mean", mean)
dump_cpp_vector("inv_std", inv_std)

 */

TEST(ComputeMeanAndInvStd, Case1) {
  std::vector<float> x = {
      0.49671414f,  -0.13826430f, 0.64768857f, 1.52302980f,  -0.23415338f,
      -0.23413695f, 1.57921278f,  0.76743472f, -0.46947438f, 0.54256004f,
      -0.46341768f, -0.46572974f, 0.24196227f, -1.91328025f, -1.72491789f,
      -0.56228751f, -1.01283109f, 0.31424734f, -0.90802407f, -1.41230369f,
      1.46564877f,  -0.22577630f, 0.06752820f, -1.42474818f,
  };

  std::vector<float> expected_mean = {
      0.35246629f, -0.67410338f, -0.02026373f,
      0.31938151f, -0.41071847f, -0.45259190f,
  };

  std::vector<float> expected_inv_std = {
      1.13103926f, 0.94854516f, 0.83320111f,
      1.24679470f, 2.52932906f, 1.59057319f,
  };

  std::vector<float> mean;
  std::vector<float> inv_std;

  int32_t num_rows = 4;
  int32_t num_cols = 6;

  ComputeMeanAndInvStd(x.data(), num_rows, num_cols, &mean, &inv_std);

  ASSERT_EQ(mean.size(), num_cols);
  ASSERT_EQ(inv_std.size(), num_cols);

  for (int32_t i = 0; i < num_cols; ++i) {
    EXPECT_NEAR(mean[i], expected_mean[i], 1e-6f) << "at index " << i;
    EXPECT_NEAR(inv_std[i], expected_inv_std[i], 1e-6f) << "at index " << i;
  }
}

TEST(NemoNormalizePerFeature, NearConstantFeatureStaysBounded) {
  // A feature pinned at a constant log floor with one slightly-off frame,
  // as produced by a mel bin with no energy. E[x^2] - E[x]^2 cancels to 0
  // in float32 here, which used to normalize the off-floor frame to
  // magnitudes in the thousands (7510 with these exact values).
  int32_t num_frames = 1000;
  int32_t feature_dim = 2;
  std::vector<float> x(num_frames * feature_dim);
  for (int32_t i = 0; i < num_frames; ++i) {
    x[i * feature_dim] = -15.94f;
    x[i * feature_dim + 1] = static_cast<float>(i % 7);
  }
  x[(num_frames / 2) * feature_dim] = -15.94f + 0.075f;

  NemoNormalizePerFeature(x.data(), num_frames, feature_dim);

  for (int32_t i = 0; i < num_frames; ++i) {
    EXPECT_LE(std::fabs(x[i * feature_dim]), 100.0f) << "at frame " << i;
  }
}

TEST(NemoNormalizePerFeature, ConstantFeatureNormalizesToZero) {
  int32_t num_frames = 8;
  int32_t feature_dim = 1;
  std::vector<float> x(num_frames, 3.5f);

  NemoNormalizePerFeature(x.data(), num_frames, feature_dim);

  for (int32_t i = 0; i < num_frames; ++i) {
    EXPECT_NEAR(x[i], 0.0f, 1e-6f) << "at frame " << i;
  }
}

TEST(NemoNormalizePerFeature, SampleVariance) {
  std::vector<float> x{1.0f, 2.0f, 3.0f};
  NemoNormalizePerFeature(x.data(), 3, 1, true);
  EXPECT_NEAR(x[0], -1.0f, 2e-5f);
  EXPECT_NEAR(x[1], 0.0f, 1e-6f);
  EXPECT_NEAR(x[2], 1.0f, 2e-5f);
}

TEST(NemoNormalizePerFeature, SingleFrameSampleVariance) {
  std::vector<float> x{3.0f, -2.0f};
  NemoNormalizePerFeature(x.data(), 1, 2, true);
  EXPECT_EQ(x[0], 0.0f);
  EXPECT_EQ(x[1], 0.0f);
}

TEST(LogSumExp, MatchesDoublePrecisionReference) {
  std::vector<float> logits = {1000.0f, 999.0f, 998.5f, 995.0f, -10.0f};
  float got = LogSumExp(logits.data(), static_cast<int32_t>(logits.size()));

  double m = 1000.0;
  double sum = 0.0;
  for (float v : logits) {
    sum += std::exp(static_cast<double>(v) - m);
  }
  double expected = m + std::log(sum);

  EXPECT_FALSE(std::isnan(got));
  EXPECT_FALSE(std::isinf(got));
  EXPECT_NEAR(got, static_cast<float>(expected), 1e-4f);
}

TEST(LogSoftmax, MatchesReference1DAnd2D) {
  std::vector<float> logits = {2.5f, -1.0f, 0.25f, 3.75f, 100.0f, 99.0f, 98.0f,
                               97.0f};
  std::vector<float> got = logits;
  LogSoftmax(got.data(), 4, 2);

  for (int32_t row = 0; row < 2; ++row) {
    double m = -1e30;
    for (int32_t col = 0; col < 4; ++col) {
      m = std::max(m, static_cast<double>(logits[row * 4 + col]));
    }
    double sum = 0.0;
    for (int32_t col = 0; col < 4; ++col) {
      sum += std::exp(static_cast<double>(logits[row * 4 + col]) - m);
    }
    double offset = m + std::log(sum);
    for (int32_t col = 0; col < 4; ++col) {
      double expected = static_cast<double>(logits[row * 4 + col]) - offset;
      EXPECT_NEAR(got[row * 4 + col], static_cast<float>(expected), 1e-5f);
    }
  }
}

TEST(LogSoftmax, HandlesSingleAndEmptyInput) {
  float single = -42.0f;
  LogSoftmax(&single, 1);
  EXPECT_NEAR(single, 0.0f, 1e-6f);

  float untouched = 7.0f;
  LogSoftmax(&untouched, 0);
  EXPECT_EQ(untouched, 7.0f);
}

TEST(TopkIndex, SmallKBoundaryTiesAndClamping) {
  std::vector<float> values = {1.0f, 5.0f, 3.0f, 5.0f, -2.0f, 4.0f, 5.0f};

  EXPECT_TRUE(TopkIndex(values.data(), 7, 0).empty());
  EXPECT_TRUE(TopkIndex(values.data(), 7, -3).empty());

  // Ties prefer smaller indices.
  EXPECT_EQ(TopkIndex(values.data(), 7, 1), (std::vector<int32_t>{1}));
  EXPECT_EQ(TopkIndex(values.data(), 7, 4), (std::vector<int32_t>{1, 3, 6, 5}));
  EXPECT_EQ(TopkIndex(values.data(), 7, 10),
            (std::vector<int32_t>{1, 3, 6, 5, 2, 0, 4}));

  // Compare small-k boundary (32) and fallback path (33) on 80 elements.
  std::vector<float> large(80);
  for (int32_t i = 0; i < 80; ++i) {
    large[i] = static_cast<float>((i * 37) % 80) - 40.0f;
  }

  auto top32 = TopkIndex(large.data(), 80, 32);
  auto top33 = TopkIndex(large.data(), 80, 33);
  ASSERT_EQ(top32.size(), 32u);
  ASSERT_EQ(top33.size(), 33u);
  for (int32_t i = 0; i < 32; ++i) {
    EXPECT_EQ(top32[i], top33[i]);
    if (i > 0) {
      EXPECT_GE(large[top32[i - 1]], large[top32[i]]);
    }
  }
}

TEST(NemoNormalizePerFeature, ConstantLogFloorSampleVariance) {
  for (int32_t frames : {112, 672}) {
    std::vector<float> x(frames * 2, -15.94f);
    NemoNormalizePerFeature(x.data(), frames, 2, true);
    for (float value : x) {
      EXPECT_EQ(value, 0.0f);
    }
  }
}

}  // namespace sherpa_onnx
