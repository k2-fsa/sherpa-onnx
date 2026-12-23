// sherpa-onnx/csrc/online-ctc-fst-decoder-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/online-ctc-fst-decoder.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fst/fstlib.h"
#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/online-stream.h"

namespace sherpa_onnx {

namespace {

constexpr int32_t kVocabSize = 3;  // 0 is blank

// A graph that accepts only blanks and the given token
fst::StdVectorFst MakeGraph(int32_t token) {
  fst::StdVectorFst graph;
  auto s = graph.AddState();
  graph.SetStart(s);
  graph.SetFinal(s, fst::TropicalWeight::One());
  // input labels are token ID + 1
  graph.AddArc(s, fst::StdArc(1, 0, fst::TropicalWeight::One(), s));
  graph.AddArc(s, fst::StdArc(token + 1, token, fst::TropicalWeight::One(), s));
  return graph;
}

// Tokens 1 and 2 are equally likely in every other frame, so the graph decides
std::vector<float> MakeLogProbs() {
  const float hi = std::log(0.45f);
  const float lo = std::log(0.1f);
  return {lo, hi, hi, std::log(0.8f), lo, lo};
}

class OnlineCtcFstDecoderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    filename_ = ::testing::TempDir() + "online-ctc-fst-decoder-test.fst";
    ASSERT_TRUE(MakeGraph(1).Write(filename_));
    decoder_ = std::make_unique<OnlineCtcFstDecoder>(
        OnlineCtcFstDecoderConfig(filename_, 3000), 0);
  }

  void TearDown() override { std::remove(filename_.c_str()); }

  std::string filename_;
  std::unique_ptr<OnlineCtcFstDecoder> decoder_;
};

}  // namespace

TEST_F(OnlineCtcFstDecoderTest, EachStreamUsesItsGraph) {
  OnlineStream a;
  a.SetFasterDecoder(decoder_->CreateFasterDecoder());

  OnlineStream b;
  auto graph = std::make_shared<const fst::StdVectorFst>(MakeGraph(2));
  std::weak_ptr<const fst::StdVectorFst> watch = graph;
  b.SetFasterDecoder(decoder_->CreateFasterDecoder(*graph), graph);
  graph.reset();
  ASSERT_FALSE(watch.expired());

  const std::vector<float> one_stream = MakeLogProbs();
  std::vector<float> log_probs = one_stream;
  log_probs.insert(log_probs.end(), one_stream.begin(), one_stream.end());

  OnlineStream *ss[] = {&a, &b};
  std::vector<OnlineCtcDecoderResult> results(2);
  for (int32_t i = 0; i != 2; ++i) {
    decoder_->Decode(log_probs.data(), 2, 2, kVocabSize, &results, ss, 2);
  }

  EXPECT_EQ(results[0].tokens, (std::vector<int64_t>{1, 1}));
  EXPECT_EQ(results[1].tokens, (std::vector<int64_t>{2, 2}));
}

}  // namespace sherpa_onnx
