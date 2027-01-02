// sherpa-onnx/csrc/autoregressive-beam-search.h
//
// Copyright (c)  2026  graehl

#ifndef SHERPA_ONNX_CSRC_AUTOREGRESSIVE_BEAM_SEARCH_H_
#define SHERPA_ONNX_CSRC_AUTOREGRESSIVE_BEAM_SEARCH_H_

#include <cstdint>
#include <memory>
#include <vector>

namespace sherpa_onnx {

/** The decoder of an encoder-decoder model, run on one utterance.
 *
 * A subclass wraps the ONNX decoder of a model and defines what a cache is.
 * The search never looks inside a cache. It keeps one for each hypothesis, and
 * several hypotheses may continue from the same one, so Step() must not modify
 * the cache it is given.
 */
class AutoregressiveStepper {
 public:
  virtual ~AutoregressiveStepper() = default;

  /** Run the decoder on the prompt.
   *
   * @param logits On return, the logits of the first token.
   *
   * @return Return the cache after the prompt.
   */
  virtual std::shared_ptr<void> Start(std::vector<float> *logits) = 0;

  /** Run the decoder on one more token.
   *
   * @param token The last token of a hypothesis.
   * @param num_tokens Number of tokens in the hypothesis, including `token`
   *                   and excluding the prompt. It is at least 1.
   * @param cache The cache from before `token`.
   * @param logits On return, the logits of the next token.
   *
   * @return Return the cache after `token`.
   */
  virtual std::shared_ptr<void> Step(int32_t token, int32_t num_tokens,
                                     const std::shared_ptr<void> &cache,
                                     std::vector<float> *logits) = 0;
};

/** Beam search for encoder-decoder models.
 *
 * The score of a hypothesis is the sum of the log probabilities of its tokens
 * and of eos. With beam_size == 1, it is the same as greedy search, except that
 * rounding can change which of two nearly equal tokens is better.
 *
 * @param stepper The decoder. Not owned.
 * @param eos ID of the token that ends a transcript.
 * @param max_tokens Maximum number of tokens to return.
 * @param beam_size Number of hypotheses to keep after each step. At least 1.
 *
 * @return Return the tokens of the best hypothesis, without eos.
 */
std::vector<int32_t> AutoregressiveBeamSearch(AutoregressiveStepper *stepper,
                                              int32_t eos, int32_t max_tokens,
                                              int32_t beam_size);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_AUTOREGRESSIVE_BEAM_SEARCH_H_
