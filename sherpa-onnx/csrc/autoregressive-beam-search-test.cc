// sherpa-onnx/csrc/autoregressive-beam-search-test.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"

#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "sherpa-onnx/csrc/math.h"

namespace sherpa_onnx {

namespace {

using Tokens = std::vector<int32_t>;

constexpr int32_t kEos = 0;

// The logits are a function of the tokens so far, which are also the cache.
class FakeStepper : public AutoregressiveStepper {
 public:
  using LogitsFn = std::function<std::vector<float>(const Tokens &)>;

  explicit FakeStepper(LogitsFn fn) : fn_(std::move(fn)) {}

  std::shared_ptr<void> Start(std::vector<float> *logits) override {
    *logits = fn_({});
    return std::make_shared<Tokens>();
  }

  std::shared_ptr<void> Step(int32_t token, int32_t num_tokens,
                             const std::shared_ptr<void> &cache,
                             std::vector<float> *logits) override {
    auto tokens = std::make_shared<Tokens>(*static_cast<Tokens *>(cache.get()));
    tokens->push_back(token);
    EXPECT_EQ(static_cast<int32_t>(tokens->size()), num_tokens);

    *logits = fn_(*tokens);
    return tokens;
  }

 private:
  LogitsFn fn_;
};

std::vector<float> LogProbs(std::vector<float> probs) {
  for (auto &p : probs) {
    p = std::log(p);
  }

  return probs;
}

// 1 is the best first token, but 2 starts the best sequence.
std::vector<float> GardenPath(const Tokens &tokens) {
  if (tokens.empty()) {
    return LogProbs({0.01f, 0.55f, 0.44f});
  }

  if (tokens == Tokens{1}) {
    return LogProbs({0.4f, 0.3f, 0.3f});
  }

  return LogProbs({0.98f, 0.01f, 0.01f});
}

}  // namespace

TEST(AutoregressiveBeamSearch, FindsABetterSequenceThanGreedy) {
  FakeStepper stepper(GardenPath);

  EXPECT_EQ(AutoregressiveBeamSearch(&stepper, kEos, 10, 1), Tokens{1});
  EXPECT_EQ(AutoregressiveBeamSearch(&stepper, kEos, 10, 2), Tokens{2});
}

// 2 has the better last step, but 1 has the better sum.
TEST(AutoregressiveBeamSearch, AddsUpScores) {
  FakeStepper stepper([](const Tokens &tokens) {
    if (tokens.empty()) {
      return LogProbs({0.01f, 0.9f, 0.09f});
    }

    if (tokens == Tokens{1}) {
      return LogProbs({0.6f, 0.2f, 0.2f});
    }

    return LogProbs({0.98f, 0.01f, 0.01f});
  });

  EXPECT_EQ(AutoregressiveBeamSearch(&stepper, kEos, 10, 2), Tokens{1});
}

// Ending at once is only second best at first, but wins later.
TEST(AutoregressiveBeamSearch, KeepsFinishedHypotheses) {
  FakeStepper stepper([](const Tokens &tokens) {
    if (tokens.empty()) {
      return LogProbs({0.4f, 0.5f, 0.1f});
    }

    return LogProbs({0.34f, 0.33f, 0.33f});
  });

  EXPECT_TRUE(AutoregressiveBeamSearch(&stepper, kEos, 10, 2).empty());
}

TEST(AutoregressiveBeamSearch, BeamOneIsGreedy) {
  constexpr int32_t kVocabSize = 6;
  constexpr int32_t kMaxTokens = 12;

  for (int32_t seed = 0; seed != 50; ++seed) {
    auto fn = [seed](const Tokens &tokens) {
      std::seed_seq seq(tokens.begin(), tokens.end());
      std::vector<uint32_t> s(1);
      seq.generate(s.begin(), s.end());
      std::mt19937 rng(s[0] + seed);
      std::vector<float> logits(kVocabSize);
      for (auto &v : logits) {
        v = (rng() % 1000) / 200.0f;
      }

      return logits;
    };

    Tokens greedy;
    while (static_cast<int32_t>(greedy.size()) < kMaxTokens) {
      auto logits = fn(greedy);
      int32_t token = MaxElementIndex(logits.data(), kVocabSize);
      if (token == kEos) {
        break;
      }

      greedy.push_back(token);
    }

    FakeStepper stepper(fn);
    EXPECT_EQ(AutoregressiveBeamSearch(&stepper, kEos, kMaxTokens, 1), greedy)
        << "seed " << seed;
  }
}

TEST(AutoregressiveBeamSearch, StopsAtMaxTokens) {
  FakeStepper stepper(
      [](const Tokens &) { return LogProbs({0.01f, 0.9f, 0.09f}); });

  EXPECT_EQ(AutoregressiveBeamSearch(&stepper, kEos, 3, 4), (Tokens{1, 1, 1}));
  EXPECT_TRUE(AutoregressiveBeamSearch(&stepper, kEos, 0, 4).empty());
}

TEST(AutoregressiveBeamSearch, ReturnsNothingWhenEosIsBest) {
  FakeStepper stepper(
      [](const Tokens &) { return LogProbs({0.9f, 0.05f, 0.05f}); });

  EXPECT_TRUE(AutoregressiveBeamSearch(&stepper, kEos, 10, 4).empty());
}

}  // namespace sherpa_onnx
