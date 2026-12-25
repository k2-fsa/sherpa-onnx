// sherpa-onnx/csrc/utils.h
//
// Copyright      2023  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_UTILS_H_
#define SHERPA_ONNX_CSRC_UTILS_H_

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "kaldi-hmm-gmm/csrc/eigen.h"
#include "sherpa-onnx/csrc/symbol-table.h"
#include "ssentencepiece/csrc/ssentencepiece.h"

namespace sherpa_onnx {

/* Return a copy of 'in' with duplicate elements removed.
 *
 * First occurrence of each element is kept.
 *
 * @param in The input vector to deduplicate. Must be hashable.
 * @return A new vector containing the unique elements of 'in' in their
 *         original order of first appearance.
 */
template <typename T>
std::vector<T> Deduplicate(const std::vector<T> &in) {
  std::vector<T> out;
  out.reserve(in.size());
  std::unordered_set<T> seen;
  seen.reserve(in.size());
  for (const auto &x : in) {
    if (seen.insert(x).second) out.push_back(x);
  }
  return out;
}

/* Encode the hotwords in an input stream to be tokens ids.
 *
 * @param is The input stream, it contains several lines, one hotword for each
 *           line. For each hotword, the tokens (cjkchar or bpe) are separated
 *           by spaces.
 * @param symbol_table  The tokens table mapping symbols to ids. All the symbols
 *                      in the stream should be in the symbol_table, if not this
 *                      function returns false.
 *
 * @@param hotwords  The encoded ids to be written to.
 *
 * @return  If all the symbols from ``is`` are in the symbol_table, returns true
 *          otherwise returns false and all the outputs are cleared.
 */
bool EncodeHotwords(std::istream &is, const std::string &modeling_unit,
                    const SymbolTable &symbol_table,
                    const ssentencepiece::Ssentencepiece *bpe_encoder,
                    std::vector<std::vector<int32_t>> *hotwords_id,
                    std::vector<float> *boost_scores);

/* Encode the keywords in an input stream to be tokens ids.
 *
 * @param is The input stream, it contains several lines, one hotword for each
 *           line. For each hotword, the tokens (cjkchar or bpe) are separated
 *           by spaces, it might contain boosting score (starting with :),
 *           triggering threshold (starting with #) and keyword string (starting
 *           with @) too.
 * @param symbol_table  The tokens table mapping symbols to ids. All the symbols
 *                      in the stream should be in the symbol_table, if not this
 *                      function returns false.
 *
 * @param keywords_id The encoded ids to be written to.
 * @param keywords The original keyword string to be written to.
 * @param boost_scores  The boosting score for each keyword to be written to.
 * @param threshold  The triggering threshold for each keyword to be written to.
 *
 * @return  If all the symbols from ``is`` are in the symbol_table, returns true
 *          otherwise returns false and all the outputs are cleared.
 */
bool EncodeKeywords(std::istream &is, const SymbolTable &symbol_table,
                    std::vector<std::vector<int32_t>> *keywords_id,
                    std::vector<std::string> *keywords,
                    std::vector<float> *boost_scores,
                    std::vector<float> *threshold);

/* Pad feature rows to the AM input window of an exported kaldi nnet3
 * model: pad_left copies of the first row go before the T rows of
 * feat_dim floats and pad_right copies of the last row after them.
 *
 * @param feats  T rows of feat_dim features, flat.
 * @param T  number of input rows.
 * @param feat_dim  width of one input row.
 * @param pad_left  rows to add before the first input row.
 * @param pad_right  rows to add after the last input row.
 *
 * @return the window matrix of (pad_left + T + pad_right) rows.
 */
khg::FloatMatrix PadFeatures(const std::vector<float> &feats, int32_t T,
                             int32_t feat_dim, int32_t pad_left,
                             int32_t pad_right);

/* Repeat one i-vector over the rows of the AM input window.
 *
 * @param ivector  one i-vector.
 * @param num_rows  number of window rows.
 *
 * @return the window matrix of num_rows copies of the i-vector.
 */
khg::FloatMatrix PadIvector(const khg::FloatVector &ivector,
                            int32_t num_rows);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_UTILS_H_
