// sherpa-onnx/csrc/kaldi-decoder-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation
#include "sherpa-onnx/csrc/kaldi-decoder.h"

#include <array>
#include <memory>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <vector>

#include "fst/fst.h"
#include "fst/symbol-table.h"
#include "fst/vector-fst.h"
#include "gtest/gtest.h"
#include "kaldi-decoder/csrc/decodable-matrix.h"
#include "kaldi-decoder/csrc/eigen.h"
#include "kaldi-decoder/csrc/transition-information.h"
#include "kaldi-hmm-gmm/csrc/transition-model.h"

namespace sherpa_onnx {
namespace {

constexpr int32_t kNumPdfs = 4;

// Minimal TransitionInformation: 4 transition-ids (1..4) mapping to
// pdf-ids 0..3, one phone.
class FakeTransitionInformation : public khg::TransitionModel {
 public:
  bool TransitionIdsEquivalent(int32_t trans_id1,
                               int32_t trans_id2) const override {
    return trans_id1 == trans_id2;
  }
  bool TransitionIdIsStartOfPhone(int32_t /*trans_id*/) const override {
    return true;
  }
  int32_t TransitionIdToPhone(int32_t /*trans_id*/) const override { return 1; }
  bool IsFinal(int32_t /*trans_id*/) const override { return true; }
  bool IsSelfLoop(int32_t /*trans_id*/) const override { return false; }
  const std::vector<int32_t> &TransitionIdToPdfArray() const override {
    return tid2pdf_;
  }
  int32_t NumPdfs() const override { return kNumPdfs; }

 private:
  // index = transition-id; index 0 unused
  std::vector<int32_t> tid2pdf_ = {0, 0, 1, 2, 3};
};

// A tiny in-memory graph:
//   0 --tid1/word10--> 1 --tid2/word20--> 2 (final)
//   0 --tid3/word30--> 3 --tid4/word0 --> 2
// Built programmatically: no model files.
std::unique_ptr<fst::VectorFst<fst::StdArc>> BuildTinyGraph() {
  auto fst = std::make_unique<fst::VectorFst<fst::StdArc>>();
  auto s0 = fst->AddState();
  auto s1 = fst->AddState();
  auto s2 = fst->AddState();
  auto s3 = fst->AddState();
  fst->SetStart(s0);
  fst->AddArc(s0, fst::StdArc(1, 10, fst::StdArc::Weight::One(), s1));
  fst->AddArc(s1, fst::StdArc(2, 20, fst::StdArc::Weight::One(), s2));
  fst->AddArc(s0, fst::StdArc(3, 30, fst::StdArc::Weight::One(), s3));
  fst->AddArc(s3, fst::StdArc(4, 0, fst::StdArc::Weight::One(), s2));
  fst->SetFinal(s2, fst::StdArc::Weight::One());
  return fst;
}

std::unique_ptr<fst::SymbolTable> BuildWords(bool with_twenty) {
  auto words = std::make_unique<fst::SymbolTable>();
  words->AddSymbol("<eps>", 0);
  words->AddSymbol("ten", 10);
  if (with_twenty) {
    words->AddSymbol("twenty", 20);
  }
  words->AddSymbol("thirty", 30);
  return words;
}

KaldiDecoder BuildDecoder(bool with_twenty = true) {
  return KaldiDecoder(BuildTinyGraph(),
                      std::make_unique<FakeTransitionInformation>(),
                      BuildWords(with_twenty));
}

// 2 rows x kNumPdfs, row-major; `a` / `b` are the favored pdf-ids of
// row 0 / row 1.
std::array<float, 2 * kNumPdfs> BuildLogProbs(int32_t a, int32_t b) {
  std::array<float, 2 * kNumPdfs> v = {};
  v[a] = 5.0f;
  v[kNumPdfs + b] = 5.0f;
  return v;
}

KaldiDecodeOptions DefaultOptions() {
  KaldiDecodeOptions opts;
  opts.acoustic_scale = 1.0f;
  return opts;
}

TEST(KaldiDecoder, BestPathText) {
  KaldiDecoder decoder = BuildDecoder();
  EXPECT_EQ(decoder.NumPdfs(), kNumPdfs);

  // pdf 0 then pdf 1: tid1 tid2 -> "ten twenty"
  auto lp = BuildLogProbs(0, 1);
  EXPECT_EQ(decoder.Decode(lp.data(), 2, kNumPdfs, DefaultOptions()),
            "ten twenty");

  // pdf 2 then pdf 3: tid3 tid4 -> "thirty" (word id 0 is skipped)
  lp = BuildLogProbs(2, 3);
  EXPECT_EQ(decoder.Decode(lp.data(), 2, kNumPdfs, DefaultOptions()), "thirty");
}

TEST(KaldiDecoder, UnknownWordIdAndEmptyInput) {
  KaldiDecoder decoder = BuildDecoder(/*with_twenty=*/false);
  auto lp = BuildLogProbs(0, 1);
  EXPECT_EQ(decoder.Decode(lp.data(), 2, kNumPdfs, DefaultOptions()),
            "ten <20>");

  EXPECT_EQ(decoder.Decode(nullptr, 0, kNumPdfs, DefaultOptions()), "");
}

using Kind = WordBoundaryKind;
using Rows = std::vector<std::pair<int32_t, int32_t>>;

// silence, a 3-phone word, a 1-phone word, silence, a 2-phone word
TEST(GroupPhonesIntoWords, WordsBetweenSilences) {
  Rows rows;
  ASSERT_TRUE(GroupPhonesIntoWords({{Kind::kNonword, 5},
                                    {Kind::kBegin, 3},
                                    {Kind::kInternal, 2},
                                    {Kind::kEnd, 4},
                                    {Kind::kSingleton, 6},
                                    {Kind::kNonword, 7},
                                    {Kind::kBegin, 1},
                                    {Kind::kEnd, 2}},
                                   &rows));
  EXPECT_EQ(rows, (Rows{{5, 14}, {14, 20}, {27, 30}}));
}

TEST(GroupPhonesIntoWords, NoPhones) {
  Rows rows = {{1, 2}};
  ASSERT_TRUE(GroupPhonesIntoWords({}, &rows));
  EXPECT_TRUE(rows.empty());

  ASSERT_TRUE(GroupPhonesIntoWords({{Kind::kNonword, 9}}, &rows));
  EXPECT_TRUE(rows.empty());
}

// While streaming, the alignment may stop inside a word.
TEST(GroupPhonesIntoWords, PartialWordEndsWithTheAlignment) {
  Rows rows;
  ASSERT_TRUE(GroupPhonesIntoWords(
      {{Kind::kSingleton, 2}, {Kind::kBegin, 3}, {Kind::kInternal, 4}},
      &rows));
  EXPECT_EQ(rows, (Rows{{0, 2}, {2, 9}}));
}

TEST(GroupPhonesIntoWords, RejectsPhonesThatMakeNoWords) {
  Rows rows;
  EXPECT_FALSE(GroupPhonesIntoWords({{Kind::kEnd, 1}}, &rows));
  EXPECT_FALSE(GroupPhonesIntoWords({{Kind::kInternal, 1}}, &rows));
  EXPECT_FALSE(
      GroupPhonesIntoWords({{Kind::kBegin, 1}, {Kind::kBegin, 1}}, &rows));
  EXPECT_FALSE(
      GroupPhonesIntoWords({{Kind::kBegin, 1}, {Kind::kSingleton, 1}}, &rows));
  EXPECT_FALSE(
      GroupPhonesIntoWords({{Kind::kBegin, 1}, {Kind::kNonword, 1}}, &rows));
  EXPECT_FALSE(GroupPhonesIntoWords({{Kind::kUnknown, 1}}, &rows));
}

// Without graph/phones/word_boundary.int the text is unchanged and no
// word is placed.
TEST(KaldiDecoder, NoWordSpansWithoutWordBoundary) {
  KaldiDecoder decoder = BuildDecoder();
  EXPECT_FALSE(decoder.HasWordBoundary());
  auto lp = BuildLogProbs(0, 1);
  std::vector<KaldiDecoder::WordSpan> spans(1);
  EXPECT_EQ(decoder.Decode(lp.data(), 2, kNumPdfs, DefaultOptions(), &spans),
            "ten twenty");
  EXPECT_TRUE(spans.empty());
}

// The decodable scores a transition-id with acoustic_scale times the
// row value of its pdf.
TEST(KaldiDecoder, DecodableScaling) {
  FakeTransitionInformation tm;
  kaldi_decoder::FloatMatrix likes(2, kNumPdfs);
  likes.setZero();
  likes(0, 0) = 4.0f;
  likes(1, 3) = -2.0f;

  kaldi_decoder::DecodableMatrixScaledMapped decodable(tm, likes, 0.25f);
  EXPECT_EQ(decodable.NumFramesReady(), 2);
  EXPECT_FLOAT_EQ(decodable.LogLikelihood(0, 1), 1.0f);   // pdf 0
  EXPECT_FLOAT_EQ(decodable.LogLikelihood(1, 4), -0.5f);  // pdf 3
  EXPECT_FLOAT_EQ(decodable.LogLikelihood(1, 1), 0.0f);
}

// Thread-safety of the sharing design: ONE shared KaldiDecoder, many
// threads decoding at the same time.  Every result must equal the
// serial reference.
TEST(KaldiDecoder, ConcurrentDecodesShareOneDecoder) {
  KaldiDecoder decoder = BuildDecoder();
  auto lp_a = BuildLogProbs(0, 1);
  auto lp_b = BuildLogProbs(2, 3);
  const std::string ref_a =
      decoder.Decode(lp_a.data(), 2, kNumPdfs, DefaultOptions());
  const std::string ref_b =
      decoder.Decode(lp_b.data(), 2, kNumPdfs, DefaultOptions());

  constexpr int32_t kNumThreads = 8;
  constexpr int32_t kNumIters = 50;
  std::array<std::thread, kNumThreads> threads;
  std::array<int32_t, kNumThreads> num_errors = {};
  for (int32_t i = 0; i != kNumThreads; ++i) {
    threads[i] = std::thread([&, i]() {
      for (int32_t k = 0; k != kNumIters; ++k) {
        bool use_a = (i + k) % 2 == 0;
        const auto &lp = use_a ? lp_a : lp_b;
        std::string text =
            decoder.Decode(lp.data(), 2, kNumPdfs, DefaultOptions());
        if (text != (use_a ? ref_a : ref_b)) {
          num_errors[i] += 1;
        }
      }
    });
  }
  for (auto &t : threads) {
    t.join();
  }
  for (int32_t n : num_errors) {
    EXPECT_EQ(n, 0);
  }
}

}  // namespace
}  // namespace sherpa_onnx
