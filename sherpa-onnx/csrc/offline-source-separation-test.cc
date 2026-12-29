// sherpa-onnx/csrc/offline-source-separation-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-source-separation.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#if SHERPA_ONNX_ENABLE_C_API
#include "sherpa-onnx/c-api/cxx-api.h"
#endif
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/wave-reader.h"

namespace sherpa_onnx {

// Please see .github/scripts/test-offline-source-separation.sh for how to
// download the following files.
static constexpr const char *kSpleeterVocals =
    "/tmp/sherpa-onnx-spleeter-2stems-fp16/vocals.fp16.onnx";
static constexpr const char *kSpleeterAccompaniment =
    "/tmp/sherpa-onnx-spleeter-2stems-fp16/accompaniment.fp16.onnx";
static constexpr const char *kUvrModel = "/tmp/UVR-MDX-NET-Voc_FT.onnx";
static constexpr const char *kWave = "/tmp/qi-feng-le-zh.wav";

class OfflineSourceSeparationCallbackTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (const char *f :
         {kSpleeterVocals, kSpleeterAccompaniment, kUvrModel, kWave}) {
      if (!FileExists(f)) {
        GTEST_SKIP() << "Test file not found: " << f;
      }
    }

    bool is_ok = false;
    input_.samples.data =
        ReadWaveMultiChannel(kWave, &input_.sample_rate, &is_ok);
    ASSERT_TRUE(is_ok);

    // 17 seconds need 2 chunks with both models
    size_t num_samples = 17 * input_.sample_rate;
    for (auto &samples : input_.samples.data) {
      ASSERT_GT(samples.size(), num_samples);
      samples.resize(num_samples);
    }
  }

  void Check(const OfflineSourceSeparationConfig &config) const {
    OfflineSourceSeparation ss(config);

    int32_t num_calls = 0;
    int32_t num_total = 0;
    int32_t ret = 0;
    auto callback = [&](int32_t, int32_t total, void *) -> int32_t {
      num_calls += 1;
      num_total = total;
      return ret;
    };

    // never stop
    auto output = ss.Process(input_, callback);
    EXPECT_EQ(static_cast<int32_t>(output.stems.size()), ss.GetNumberOfStems());
    EXPECT_EQ(output.sample_rate, ss.GetOutputSampleRate());
    EXPECT_EQ(num_calls, num_total);
    EXPECT_EQ(num_total, 2);

    num_calls = 0;
    ret = 1;
    output = ss.Process(input_, callback);
    EXPECT_TRUE(output.stems.empty());
    EXPECT_EQ(output.sample_rate, 0);
    EXPECT_EQ(num_calls, 1);
  }

  OfflineSourceSeparationInput input_;
};

TEST_F(OfflineSourceSeparationCallbackTest, StopSpleeter) {
  OfflineSourceSeparationConfig config;
  config.model.spleeter.vocals = kSpleeterVocals;
  config.model.spleeter.accompaniment = kSpleeterAccompaniment;
  Check(config);
}

TEST_F(OfflineSourceSeparationCallbackTest, StopUvr) {
  OfflineSourceSeparationConfig config;
  config.model.uvr.model = kUvrModel;
  Check(config);
}

#if SHERPA_ONNX_ENABLE_C_API
TEST_F(OfflineSourceSeparationCallbackTest, StopFromCxxApi) {
  cxx::OfflineSourceSeparationConfig config;
  config.model.spleeter.vocals = kSpleeterVocals;
  config.model.spleeter.accompaniment = kSpleeterAccompaniment;
  auto ss = cxx::OfflineSourceSeparation::Create(config);

  std::vector<const float *> samples;
  for (const auto &s : input_.samples.data) {
    samples.push_back(s.data());
  }

  int32_t num_calls = 0;
  auto output = ss.Process(samples.data(), samples.size(),
                           input_.samples.data[0].size(), input_.sample_rate,
                           [&num_calls](int32_t, int32_t) -> int32_t {
                             num_calls += 1;
                             return 1;
                           });

  EXPECT_TRUE(output.stems.empty());
  EXPECT_EQ(num_calls, 1);
}
#endif

}  // namespace sherpa_onnx
