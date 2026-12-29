// sherpa-onnx/csrc/autoregressive-beam-search.cc
//
// Copyright (c)  2026  graehl

#include "sherpa-onnx/csrc/autoregressive-beam-search.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/math.h"

namespace sherpa_onnx {

namespace {

struct Hypothesis {
  std::vector<int32_t> tokens;

  // The cache from before the last token. Empty if finished.
  std::shared_ptr<void> cache;

  float log_prob = 0;

  // True if it has ended with eos.
  bool finished = false;
};

}  // namespace

std::vector<int32_t> AutoregressiveBeamSearch(AutoregressiveStepper *stepper,
                                              int32_t eos, int32_t max_tokens,
                                              int32_t beam_size) {
  // The caller ensures beam_size >= 1. Do not clamp it here with
  // std::max(beam_size, 1). A bug in GCC 15 and 16 (at -O2 and above, when all
  // callers are visible, as with our default LTO) can then make TopkIndex()
  // below get 1 for every beam_size. See https://gcc.gnu.org/PR128092
  std::vector<Hypothesis> beam(1);
  std::vector<float> logits;

  for (int32_t t = 0; t < max_tokens; ++t) {
    std::vector<Hypothesis> next;

    for (auto &hyp : beam) {
      if (hyp.finished) {
        next.push_back(std::move(hyp));
        continue;
      }

      auto cache =
          t == 0 ? stepper->Start(&logits)
                 : stepper->Step(hyp.tokens.back(), t, hyp.cache, &logits);

      int32_t vocab_size = static_cast<int32_t>(logits.size());
      LogSoftmax(logits.data(), vocab_size);

      for (int32_t token : TopkIndex(logits.data(), vocab_size, beam_size)) {
        Hypothesis h;
        h.tokens = hyp.tokens;
        h.log_prob = hyp.log_prob + logits[token];

        if (token == eos) {
          h.finished = true;
        } else {
          h.tokens.push_back(token);
          h.cache = cache;
        }

        next.push_back(std::move(h));
      }
    }

    // Stable, so that ties do not depend on the standard library
    std::stable_sort(next.begin(), next.end(),
                     [](const Hypothesis &a, const Hypothesis &b) {
                       return a.log_prob > b.log_prob;
                     });

    if (static_cast<int32_t>(next.size()) > beam_size) {
      next.resize(beam_size);
    }

    beam = std::move(next);

    // Adding tokens never raises the score, so nothing can overtake a
    // finished hypothesis that is the best one.
    if (beam[0].finished) {
      break;
    }
  }

  return std::move(beam[0].tokens);
}

}  // namespace sherpa_onnx
