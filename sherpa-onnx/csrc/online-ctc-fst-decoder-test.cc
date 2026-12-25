// sherpa-onnx/csrc/online-ctc-fst-decoder-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/online-ctc-fst-decoder.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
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
    ASSERT_TRUE(MakeGraph(1).Write(filename1_));
    ASSERT_TRUE(MakeGraph(2).Write(filename2_));
    decoder_ = std::make_unique<OnlineCtcFstDecoder>(
        OnlineCtcFstDecoderConfig(filename1_, 3000), 0);
    a_.SetFasterDecoder(decoder_->CreateFasterDecoder());
    b_.SetFasterDecoder(decoder_->CreateFasterDecoder());
  }

  void TearDown() override {
    std::remove(filename1_.c_str());
    std::remove(filename2_.c_str());
  }

  // Decode one chunk of both streams in a batch
  void Decode() {
    const std::vector<float> one_stream = MakeLogProbs();
    std::vector<float> log_probs = one_stream;
    log_probs.insert(log_probs.end(), one_stream.begin(), one_stream.end());

    OnlineStream *ss[] = {&a_, &b_};
    decoder_->Decode(log_probs.data(), 2, 2, kVocabSize, &results_, ss, 2);
  }

  // What Reset() of a recognizer does to the decoder of a stream
  void Reset() {
    a_.GetFasterDecoderProcessedFrames() = 0;
    b_.GetFasterDecoderProcessedFrames() = 0;
    results_ = std::vector<OnlineCtcDecoderResult>(2);
  }

  std::string filename1_ =
      ::testing::TempDir() + "online-ctc-fst-decoder-test-1.fst";
  std::string filename2_ =
      ::testing::TempDir() + "online-ctc-fst-decoder-test-2.fst";
  std::unique_ptr<OnlineCtcFstDecoder> decoder_;
  OnlineStream a_;
  OnlineStream b_;
  std::vector<OnlineCtcDecoderResult> results_{2};
};

using Tokens = std::vector<int64_t>;

}  // namespace

TEST_F(OnlineCtcFstDecoderTest, EachStreamUsesItsGraph) {
  b_.SetOption("decoding_graph", filename2_);
  Decode();
  Decode();

  EXPECT_EQ(results_[0].tokens, (Tokens{1, 1}));
  EXPECT_EQ(results_[1].tokens, (Tokens{2, 2}));
}

TEST_F(OnlineCtcFstDecoderTest, SwitchTheGraphAtReset) {
  Decode();
  b_.SetOption("decoding_graph", filename2_);
  Decode();
  EXPECT_EQ(results_[1].tokens, (Tokens{1, 1}));

  Reset();
  Decode();
  EXPECT_EQ(results_[1].tokens, (Tokens{2}));

  b_.SetOption("decoding_graph", "");
  Reset();
  Decode();
  EXPECT_EQ(results_[1].tokens, (Tokens{1}));
}

TEST_F(OnlineCtcFstDecoderTest, UnreadableGraph) {
  b_.SetOption("decoding_graph", "no-such-file.fst");
  Decode();
  EXPECT_EQ(results_[1].tokens, (Tokens{1}));
}

}  // namespace sherpa_onnx
