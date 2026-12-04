// sherpa-onnx/csrc/kaldi-ivector-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-ivector.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-hmm-gmm/csrc/diag-gmm.h"
#include "kaldi-hmm-gmm/csrc/eigen.h"
#include "kaldi-hmm-gmm/csrc/ivector-extractor.h"
#include "kaldi-hmm-gmm/csrc/online-ivector-extractor.h"
#include "kaldi_native_io/csrc/io-funcs.h"
#include "kaldi_native_io/csrc/kaldi-matrix.h"
#include "kaldi_native_io/csrc/kaldi-vector.h"

namespace sherpa_onnx {
namespace {

constexpr int32_t kFeatDim = 2;
constexpr int32_t kIvectorDim = 2;
constexpr int32_t kNumGauss = 2;

// A tiny i-vector extractor in kaldi's binary format (the packed
// SigmaInv matrices can only be read in binary): kNumGauss Gaussians,
// kFeatDim features, kIvectorDim i-vector dims, prior offset 100.
void BuildExtractor(khg::IvectorExtractor *extractor) {
  std::ostringstream os;
  bool binary = true;
  kaldiio::WriteToken(os, binary, "<IvectorExtractor>");
  kaldiio::WriteToken(os, binary, "<w>");
  kaldiio::Matrix<double>().Write(os, binary);
  kaldiio::WriteToken(os, binary, "<w_vec>");
  kaldiio::Vector<double>().Write(os, binary);
  kaldiio::WriteToken(os, binary, "<M>");
  kaldiio::WriteBasicType<int32_t>(os, binary, kNumGauss);
  for (int32_t i = 0; i != kNumGauss; ++i) {
    kaldiio::Matrix<double> m(kFeatDim, kIvectorDim);
    m(0, 0) = 1.0 + i;
    m(1, 1) = 0.5;
    m(0, 1) = 0.25 * i;
    m.Write(os, binary);
  }
  kaldiio::WriteToken(os, binary, "<SigmaInv>");
  for (int32_t i = 0; i != kNumGauss; ++i) {
    kaldiio::WriteToken(os, binary, "DP");
    kaldiio::WriteBasicType<int32_t>(os, binary, kFeatDim);
    // lower triangle of the identity, row by row
    std::array<double, 3> packed = {1.0, 0.0, 1.0};
    os.write(reinterpret_cast<const char *>(packed.data()),
             sizeof(double) * packed.size());
  }
  kaldiio::WriteToken(os, binary, "<IvectorOffset>");
  kaldiio::WriteBasicType<double>(os, binary, 100.0);
  kaldiio::WriteToken(os, binary, "</IvectorExtractor>");

  std::istringstream is(os.str());
  extractor->Read(is, binary);
}

void BuildUbm(khg::DiagGmm *ubm) {
  ubm->Resize(kNumGauss, kFeatDim);
  khg::FloatVector weights(kNumGauss);
  weights << 0.5f, 0.5f;
  khg::FloatMatrix means(kNumGauss, kFeatDim);
  means << -1.0f, -1.0f, 1.0f, 1.0f;
  khg::FloatMatrix inv_vars = khg::FloatMatrix::Ones(kNumGauss, kFeatDim);
  ubm->SetWeights(weights);
  ubm->SetMeans(means);
  ubm->SetInvVars(inv_vars);
  ubm->ComputeGconsts();
}

khg::OnlineIvectorExtractorConfig BuildConfig() {
  khg::OnlineIvectorExtractorConfig config;
  config.left_context = 0;
  config.right_context = 0;
  config.max_count = 100.0;
  config.lda_mat = khg::FloatMatrix::Identity(kFeatDim, kFeatDim);
  // global CMVN stats of 10 frames with mean 0 and variance 1
  config.global_cmvn_stats = khg::DoubleMatrix::Zero(2, kFeatDim + 1);
  config.global_cmvn_stats(0, kFeatDim) = 10.0;
  config.global_cmvn_stats(1, 0) = 10.0;
  config.global_cmvn_stats(1, 1) = 10.0;
  return config;
}

// num_frames x kFeatDim rows around `center`
std::vector<float> BuildFeatures(int32_t num_frames, float center) {
  std::vector<float> feats(num_frames * kFeatDim);
  for (int32_t t = 0; t != num_frames; ++t) {
    feats[t * kFeatDim] = center + 0.1f * (t % 3);
    feats[t * kFeatDim + 1] = center - 0.05f * (t % 5);
  }
  return feats;
}

class KaldiIvectorExtractorEngineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    BuildExtractor(&extractor_);
    BuildUbm(&ubm_);
    config_ = BuildConfig();
  }

  khg::IvectorExtractor extractor_;
  khg::DiagGmm ubm_;
  khg::OnlineIvectorExtractorConfig config_;
};

// The whole-utterance i-vector parity depends on the kaldi defaults of
// the extractor config; guard against khg default drift.
TEST(KaldiIvectorExtractorEngine, KaldiDefaults) {
  khg::OnlineIvectorExtractorConfig cfg;
  EXPECT_EQ(cfg.num_gselect, 5);
  EXPECT_DOUBLE_EQ(cfg.min_post, 0.025);
  EXPECT_DOUBLE_EQ(cfg.posterior_scale, 0.1);
  EXPECT_EQ(cfg.ivector_period, 10);
  EXPECT_EQ(cfg.num_cg_iters, 15);
  EXPECT_FALSE(cfg.online_cmvn_iextractor);
  EXPECT_TRUE(cfg.use_most_recent_ivector);
}

TEST_F(KaldiIvectorExtractorEngineTest, ComputeIsFiniteAndReusable) {
  ASSERT_EQ(extractor_.IvectorDim(), kIvectorDim);

  KaldiIvectorExtractorEngine engine(config_, extractor_, ubm_);
  auto feats = BuildFeatures(57, 1.0f);
  khg::FloatVector iv1 = engine.Compute(feats.data(), 57, kFeatDim);
  ASSERT_EQ(static_cast<int32_t>(iv1.size()), kIvectorDim);
  for (int32_t i = 0; i != kIvectorDim; ++i) {
    EXPECT_TRUE(std::isfinite(iv1(i))) << iv1(i);
  }

  // Compute() resets the engine: the same input gives the same output
  khg::FloatVector iv2 = engine.Compute(feats.data(), 57, kFeatDim);
  EXPECT_TRUE(iv1.isApprox(iv2, 0.0f));

  // and a fresh engine agrees with the reused one
  KaldiIvectorExtractorEngine engine2(config_, extractor_, ubm_);
  EXPECT_TRUE(engine2.Compute(feats.data(), 57, kFeatDim).isApprox(iv1, 0.0f));
}

TEST_F(KaldiIvectorExtractorEngineTest, DependsOnTheInput) {
  KaldiIvectorExtractorEngine engine(config_, extractor_, ubm_);
  auto a = BuildFeatures(40, -1.0f);
  auto b = BuildFeatures(40, 1.0f);
  EXPECT_FALSE(engine.Compute(a.data(), 40, kFeatDim).isApprox(
      engine.Compute(b.data(), 40, kFeatDim), 0.0f));
}

TEST_F(KaldiIvectorExtractorEngineTest, NoFrames) {
  KaldiIvectorExtractorEngine engine(config_, extractor_, ubm_);
  khg::FloatVector iv = engine.Compute(nullptr, 0, kFeatDim);
  ASSERT_EQ(static_cast<int32_t>(iv.size()), kIvectorDim);
  for (int32_t i = 0; i != kIvectorDim; ++i) {
    EXPECT_TRUE(std::isfinite(iv(i))) << iv(i);
  }
}

}  // namespace
}  // namespace sherpa_onnx
