// sherpa-onnx/csrc/keyword-spotter-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/keyword-spotter.h"

namespace sherpa_onnx {

namespace {

class KeywordSpotterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char *model_dir = std::getenv("SHERPA_ONNX_TEST_KWS_MODEL_DIR");
    if (!model_dir) {
      GTEST_SKIP() << "Set SHERPA_ONNX_TEST_KWS_MODEL_DIR to the directory of "
                      "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01";
    }

    std::string dir = model_dir;
    config_.model_config.transducer.encoder =
        dir + "/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx";
    config_.model_config.transducer.decoder =
        dir + "/decoder-epoch-12-avg-2-chunk-16-left-64.onnx";
    config_.model_config.transducer.joiner =
        dir + "/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx";
    config_.model_config.tokens = dir + "/tokens.txt";
    config_.model_config.num_threads = 1;
  }

  KeywordSpotterConfig config_;
};

}  // namespace

TEST_F(KeywordSpotterTest, ValidKeywordsBufCreatesSpotter) {
  config_.keywords_buf = "▁HE LL O ▁WORLD :1.5 #0.25\n";

  EXPECT_NO_THROW(KeywordSpotter spotter(config_));
}

// A malformed score or threshold must make creation fail with an exception
// that callers (e.g., the C API) can catch. It must not end the process.
TEST_F(KeywordSpotterTest, MalformedKeywordsBufThrows) {
  for (const char *line : {"▁HE LL O ▁WORLD :1.5x", "▁HE LL O ▁WORLD :x",
                           "▁HE LL O ▁WORLD #0.2abc", "▁HE LL O ▁WORLD #x",
                           "▁HE LL O ▁WORLD :1e999"}) {
    config_.keywords_buf = line;

    EXPECT_THROW(KeywordSpotter spotter(config_), std::runtime_error) << line;
  }
}

TEST_F(KeywordSpotterTest, MalformedKeywordsFileThrows) {
  // TempDir() ends with a path separator.
  std::string path =
      ::testing::TempDir() + "sherpa-onnx-kws-test-keywords.txt";
  {
    std::ofstream os(path);
    ASSERT_TRUE(os.good()) << path;
    os << "▁HE LL O ▁WORLD :1.5x\n";
  }

  config_.keywords_file = path;

  // Remove the file even if the expectation fails.
  struct Cleanup {
    explicit Cleanup(std::string p) : path(std::move(p)) {}
    ~Cleanup() { std::remove(path.c_str()); }
    std::string path;
  } cleanup(path);

  EXPECT_THROW(KeywordSpotter spotter(config_), std::runtime_error);
}

TEST_F(KeywordSpotterTest, MissingKeywordsFileThrows) {
  config_.keywords_file = "/nonexistent/sherpa-onnx-kws-keywords.txt";

  EXPECT_THROW(KeywordSpotter spotter(config_), std::runtime_error);
}

}  // namespace sherpa_onnx
