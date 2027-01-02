// sherpa-onnx/csrc/fa-ciada-search-test.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/fa-ciada-search.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

namespace {

// Scores in which nothing is likely
FaCiadaScores MakeScores(int32_t num_phones, int32_t num_steps) {
  FaCiadaScores s;
  s.num_phones = num_phones;
  s.num_steps = num_steps;
  s.band = MakeFullCiadaBand(num_phones, num_steps);
  s.change.assign(num_phones * num_steps, -10);
  s.to_pause.assign((num_phones + 1) * num_steps, -10);
  s.from_pause.assign(num_phones * num_steps, -10);
  s.pause.assign(num_steps, -0.1f);
  return s;
}

// Log probabilities in which the given unit is likely in each row
std::vector<float> MakeLogProbs(const std::vector<int32_t> &units,
                                int32_t vocab_size) {
  std::vector<float> ans(units.size() * vocab_size,
                         std::log(0.1f / (vocab_size - 1)));
  for (size_t r = 0; r != units.size(); ++r) {
    ans[r * vocab_size + units[r]] = std::log(0.9f);
  }
  return ans;
}

}  // namespace

TEST(FaCiadaSearchTest, FindsChangesAndPauses) {
  // Two words with 2 and 1 phones: a pause up to step 20, phone 0 up to 40,
  // phone 1 up to 60, a pause up to 90, and phone 2 up to 110.
  constexpr int32_t kSteps = 150;
  FaCiadaScores s = MakeScores(3, kSteps);
  s.from_pause[0 * kSteps + 20] = 10;
  s.change[1 * kSteps + 40] = 10;
  s.to_pause[2 * kSteps + 60] = 10;
  s.from_pause[2 * kSteps + 90] = 10;
  s.to_pause[3 * kSteps + 110] = 10;

  FaCiadaPath path;
  ASSERT_TRUE(SearchCiadaPath(s, {0, 0, 1}, {{}, {}, {}}, &path));

  std::vector<float> start = {20, 40, 90};
  std::vector<float> end = {40, 60, 110};
  for (int32_t k = 0; k != 3; ++k) {
    EXPECT_NEAR(path.start[k], start[k], 0.1);
    EXPECT_NEAR(path.end[k], end[k], 0.1);
  }
}

TEST(FaCiadaSearchTest, LongSilence) {
  // The weights of 5 minutes of silence do not fit into a double
  constexpr int32_t kSteps = 60000;
  FaCiadaScores s = MakeScores(1, kSteps);
  s.pause.assign(kSteps, 1);
  for (int32_t t = 50000; t != 50040; ++t) {
    s.pause[t] = -5;
  }
  s.from_pause[50000] = 10;
  s.to_pause[1 * kSteps + 50040] = 10;

  FaCiadaPath path;
  ASSERT_TRUE(SearchCiadaPath(s, {0}, {{}}, &path));
  EXPECT_NEAR(path.start[0], 50000, 0.1);
  EXPECT_NEAR(path.end[0], 50040, 0.1);
}

// Keeps only the steps of the rows that are in the band
static std::vector<float> Cut(const std::vector<float> &v,
                              const FaCiadaBand &band, int32_t num_steps) {
  std::vector<float> ans;
  for (size_t k = 0; k != v.size() / num_steps; ++k) {
    auto row = v.begin() + k * num_steps;
    ans.insert(ans.end(), row + band.begin[k], row + band.end[k]);
  }
  return ans;
}

TEST(FaCiadaSearchTest, BandAroundLongPause) {
  // Four words of one phone. There is a long pause between the second and the
  // third one, so their rows are much wider than the other ones.
  constexpr int32_t kSteps = 12000;
  std::vector<FaCiadaChoice> places = {
      {0, 25, 35}, {0, 50, 60}, {0, 2500, 2510}, {0, 2530, 2540}};
  FaCiadaScores s = MakeScores(4, kSteps);
  s.pause.assign(kSteps, 0.1f);
  for (const auto &c : places) {
    for (int32_t t = 4 * c.begin_row; t != 4 * c.end_row; ++t) {
      s.pause[t] = -5;
    }
  }
  std::vector<float> start;
  std::vector<float> end;
  for (int32_t k = 0; k != 4; ++k) {
    start.push_back(4 * places[k].begin_row + 2);
    end.push_back(4 * places[k].end_row - 2);
    s.from_pause[k * kSteps + static_cast<int32_t>(start[k])] = 12;
    s.to_pause[(k + 1) * kSteps + static_cast<int32_t>(end[k])] = 12;
  }

  FaCiadaBand band = MakeCiadaBand(places, kSteps, 400);
  EXPECT_EQ(band.begin[0], 0);
  EXPECT_EQ(band.end[4], kSteps);
  EXPECT_LT(band.Width(0), 700);
  EXPECT_GT(band.Width(1), 9000);
  EXPECT_LT(band.Width(3), 3000);

  FaCiadaScores narrow = s;
  narrow.band = band;
  narrow.change = Cut(s.change, band, kSteps);
  narrow.to_pause = Cut(s.to_pause, band, kSteps);
  narrow.from_pause = Cut(s.from_pause, band, kSteps);
  EXPECT_EQ(narrow.to_pause.size(), band.offset.back());

  FaCiadaPath path;
  std::vector<FaCiadaPhoneLength> lengths(4);
  ASSERT_TRUE(SearchCiadaPath(narrow, {0, 1, 2, 3}, lengths, &path));
  EXPECT_TRUE(IsInsideBand(path, band, kSteps));
  for (int32_t k = 0; k != 4; ++k) {
    EXPECT_NEAR(path.start[k], start[k], 0.5);
    EXPECT_NEAR(path.end[k], end[k], 0.5);
  }

  // If every change is as likely 12 steps later, then no edge is sure, and the
  // lengths of the phones are used. The band does not change the result.
  for (FaCiadaScores *p : {&s, &narrow}) {
    for (std::vector<float> *v : {&p->from_pause, &p->to_pause}) {
      std::vector<float> copy = *v;
      for (size_t i = 12; i < v->size(); ++i) {
        (*v)[i] = std::max((*v)[i], copy[i - 12]);
      }
    }
  }
  FaCiadaPath full;
  ASSERT_TRUE(SearchCiadaPath(s, {0, 1, 2, 3}, lengths, &full));
  ASSERT_TRUE(SearchCiadaPath(narrow, {0, 1, 2, 3}, lengths, &path));
  for (int32_t k = 0; k != 4; ++k) {
    EXPECT_NEAR(path.start[k], full.start[k], 0.01);
    EXPECT_NEAR(path.end[k], full.end[k], 0.01);
  }

  // The speech model has the first phone in another place
  places[0] = {0, 1500, 1510};
  EXPECT_FALSE(IsInsideBand(path, MakeCiadaBand(places, kSteps, 400), kSteps));
}

TEST(FaCiadaSearchTest, LengthsInLongSilence) {
  // One word of 4 phones, and 10 seconds of silence after it. An alignment in
  // which the word is still to come at the end of the silence has e^2000 times
  // the weight of the right one up to there.
  constexpr int32_t kSteps = 3000;
  std::vector<float> edges = {1000, 1020, 1040, 1060, 1080};
  FaCiadaScores s = MakeScores(4, kSteps);
  s.pause.assign(kSteps, 1);
  std::fill(s.pause.begin() + 1000, s.pause.begin() + 1092, -5.0f);
  // Every change is as likely 12 steps later, so that no edge is sure
  for (int32_t later : {0, 12}) {
    s.from_pause[static_cast<int32_t>(edges[0]) + later] = 10;
    for (int32_t k = 1; k != 4; ++k) {
      s.change[k * kSteps + static_cast<int32_t>(edges[k]) + later] = 10;
    }
    s.to_pause[4 * kSteps + static_cast<int32_t>(edges[4]) + later] = 10;
  }

  FaCiadaPath path;
  std::vector<FaCiadaPhoneLength> lengths(4);
  ASSERT_TRUE(SearchCiadaPath(s, {0, 0, 0, 0}, lengths, &path));
  for (int32_t k = 0; k != 4; ++k) {
    EXPECT_NEAR(path.start[k], edges[k] + 6, 7);
    EXPECT_NEAR(path.end[k], edges[k + 1] + 6, 7);
    EXPECT_GT(path.end[k], path.start[k] + 5);
  }
}

TEST(FaCiadaSearchTest, TooShort) {
  FaCiadaPath path;
  EXPECT_FALSE(
      SearchCiadaPath(MakeScores(3, 1), {0, 1, 2}, {{}, {}, {}}, &path));
  EXPECT_FALSE(SearchCiadaPath(MakeScores(9, 4), std::vector<int32_t>(9),
                               std::vector<FaCiadaPhoneLength>(9), &path));
}

TEST(FaCiadaSearchTest, ChooseInLongRecording) {
  // 400 words, each of which is one phone with two pronunciations. Word w lasts
  // 2 + w % 3 rows, and a blank follows it.
  constexpr int32_t kWords = 400;
  std::vector<std::vector<std::vector<int32_t>>> words(kWords, {{2}, {3, 4}});
  std::vector<int32_t> units;
  std::vector<int32_t> begins;
  std::vector<int32_t> ends;
  for (int32_t w = 0; w != kWords; ++w) {
    begins.push_back(static_cast<int32_t>(units.size()));
    for (int32_t i = 0; i != 2 + w % 3; ++i) {
      units.push_back(w % 5 != 0 ? 2 : i == 0 ? 3 : 4);
    }
    ends.push_back(static_cast<int32_t>(units.size()));
    units.push_back(0);
  }
  std::vector<float> log_probs = MakeLogProbs(units, 6);
  auto num_rows = static_cast<int32_t>(units.size());
  std::vector<FaCiadaChoice> ans =
      ChooseCiadaPronunciations(log_probs.data(), num_rows, 6, words, 2);
  ASSERT_EQ(ans.size(), words.size());
  for (int32_t w = 0; w != kWords; ++w) {
    EXPECT_EQ(ans[w].pronunciation, w % 5 == 0 ? 1 : 0);
    EXPECT_EQ(ans[w].begin_row, begins[w]);
    EXPECT_EQ(ans[w].end_row, ends[w]);
  }
}

TEST(FaCiadaSearchTest, ChoosePronunciations) {
  constexpr int32_t kVocabSize = 9;
  std::vector<float> log_probs =
      MakeLogProbs({0, 4, 0, 5, 0, 0, 6, 0, 7, 0}, kVocabSize);

  // The second pronunciation of the first word is said
  auto ans = ChooseCiadaPronunciations(log_probs.data(), 10, kVocabSize,
                                       {{{8, 5}, {4, 5}}, {{6, 7}}}, 4);
  ASSERT_EQ(ans.size(), 2);
  EXPECT_EQ(ans[0].pronunciation, 1);
  EXPECT_EQ(ans[0].begin_row, 1);
  EXPECT_EQ(ans[0].end_row, 4);
  EXPECT_EQ(ans[1].pronunciation, 0);

  // The second word is not in the lexicon
  ans = ChooseCiadaPronunciations(log_probs.data(), 10, kVocabSize,
                                  {{{4, 5}}, {}}, 4);
  ASSERT_EQ(ans.size(), 2);
  EXPECT_EQ(ans[1].pronunciation, -1);
  EXPECT_LE(ans[1].begin_row, 6);
  EXPECT_GE(ans[1].end_row, 9);

  // There are fewer rows than units
  ans = ChooseCiadaPronunciations(log_probs.data(), 1, kVocabSize,
                                  {{{4, 5}}, {{6, 7}}}, 4);
  EXPECT_TRUE(ans.empty());
}

}  // namespace sherpa_onnx
