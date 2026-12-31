// sherpa-onnx/csrc/utils.cc
//
// Copyright      2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/utils.h"

#include <algorithm>
#include <cassert>
#include <exception>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "sherpa-onnx/csrc/bbpe.h"
#include "sherpa-onnx/csrc/log.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

static bool ContainsUnknownToken(const std::string &line) {
  std::istringstream iss(line);
  std::string token;
  while (iss >> token) {
    if (token == "<unk>") {
      return true;
    }
  }
  return false;
}

// Split a word the way a BPE model does it: start with single characters and
// always merge the pair with the smallest token ID.
//
// ssentencepiece looks for the split with the highest total score. That is
// right only for unigram models. For BPE it returns tokens that the model does
// not emit for this word, so the hotword is never matched.
static std::vector<std::string> EncodeByMerging(
    const std::string &word, const SymbolTable &symbol_table) {
  std::vector<std::string> ans = {"\xe2\x96\x81"};  // ▁
  for (char32_t c : Utf8ToUtf32(word)) {
    ans.push_back(Utf32ToUtf8(c));
  }

  while (true) {
    int32_t best_id = std::numeric_limits<int32_t>::max();
    size_t best = 0;
    for (size_t i = 0; i + 1 < ans.size(); ++i) {
      std::string merged = ans[i] + ans[i + 1];
      if (symbol_table.Contains(merged) && symbol_table[merged] < best_id) {
        best_id = symbol_table[merged];
        best = i;
      }
    }

    if (best_id == std::numeric_limits<int32_t>::max()) {
      return ans;
    }

    ans[best] += ans[best + 1];
    ans.erase(ans.begin() + best + 1);
  }
}

static std::vector<std::string> EncodeBpe(
    const std::string &word, const SymbolTable &symbol_table,
    const ssentencepiece::Ssentencepiece *bpe_encoder) {
  std::vector<std::string> ans;
  if (symbol_table.IsBpe()) {
    ans = EncodeByMerging(word, symbol_table);
    if (std::all_of(ans.begin(), ans.end(), [&symbol_table](const auto &t) {
          return symbol_table.Contains(t);
        })) {
      return ans;
    }
    // bpe_encoder handles characters that are not in tokens.txt
  }

  ans.clear();
  bpe_encoder->Encode(word, &ans);
  return ans;
}

static bool EncodeBase(const std::vector<std::string> &lines,
                       const SymbolTable &symbol_table,
                       std::vector<std::vector<int32_t>> *ids,
                       std::vector<std::string> *phrases,
                       std::vector<float> *scores,
                       std::vector<float> *thresholds) {
  ids->clear();

  std::vector<int32_t> tmp_ids;
  std::vector<float> tmp_scores;
  std::vector<float> tmp_thresholds;
  std::vector<std::string> tmp_phrases;

  std::string word;
  bool has_scores = false;
  bool has_thresholds = false;
  bool has_phrases = false;
  bool has_error = false;

  for (const auto &line : lines) {
    float score = 0;
    float threshold = 0;
    std::string phrase = "";

    std::istringstream iss(line);
    while (iss >> word) {
      if (symbol_table.Contains(word)) {
        int32_t id = symbol_table[word];
        tmp_ids.push_back(id);
      } else {
        switch (word[0]) {
          case ':': {  // boosting score for current keyword
            // std::stof throws std::invalid_argument or std::out_of_range
            // when the remainder is not a usable number, e.g. ":x" or
            // ":1e999". Report it like any other token that cannot be used
            // instead of letting the exception reach a C caller.
            bool is_number = true;
            try {
              score = std::stof(word.substr(1));
            } catch (const std::exception &) {
              is_number = false;
            }
            if (!is_number) {
              SHERPA_ONNX_LOGE(
                  "Invalid boosting score %s at line: %s. (Hint: a boosting "
                  "score is ':' followed by a number, e.g. :1.5)",
                  word.c_str(), line.c_str());
              has_error = true;
              break;
            }
            has_scores = true;
            break;
          }
          case '#': {  // triggering threshold for current keyword
            bool is_number = true;
            try {
              threshold = std::stof(word.substr(1));
            } catch (const std::exception &) {
              is_number = false;
            }
            if (!is_number) {
              SHERPA_ONNX_LOGE(
                  "Invalid triggering threshold %s at line: %s. (Hint: a "
                  "triggering threshold is '#' followed by a number, e.g. "
                  "#0.5)",
                  word.c_str(), line.c_str());
              has_error = true;
              break;
            }
            has_thresholds = true;
            break;
          }
          case '@':  // the original keyword string
            phrase = word.substr(1);
            has_phrases = true;
            break;
          default:
            SHERPA_ONNX_LOGE(
                "Cannot find ID for token %s at line: %s. (Hint: Check the "
                "tokens.txt see if %s in it)",
                word.c_str(), line.c_str(), word.c_str());
            has_error = true;
            break;
        }
      }
    }
    ids->push_back(std::move(tmp_ids));
    tmp_ids = {};
    tmp_scores.push_back(score);
    tmp_phrases.push_back(phrase);
    tmp_thresholds.push_back(threshold);
  }

  if (has_error) {
    // All or nothing: a line with a token missing from tokens.txt, or with a
    // score or threshold that cannot be read, must not be kept with that token
    // dropped, e.g., "A <oov> C" would become "A C" and boost or trigger on a
    // different token sequence.
    ids->clear();
    if (scores != nullptr) {
      scores->clear();
    }
    if (phrases != nullptr) {
      phrases->clear();
    }
    if (thresholds != nullptr) {
      thresholds->clear();
    }
    return false;
  }

  if (scores != nullptr) {
    if (has_scores) {
      scores->swap(tmp_scores);
    } else {
      scores->clear();
    }
  }
  if (phrases != nullptr) {
    if (has_phrases) {
      *phrases = std::move(tmp_phrases);
    } else {
      phrases->clear();
    }
  }
  if (thresholds != nullptr) {
    if (has_thresholds) {
      thresholds->swap(tmp_thresholds);
    } else {
      thresholds->clear();
    }
  }
  return true;
}

bool EncodeHotwords(std::istream &is, const std::string &modeling_unit,
                    const SymbolTable &symbol_table,
                    const ssentencepiece::Ssentencepiece *bpe_encoder,
                    std::vector<std::vector<int32_t>> *hotwords,
                    std::vector<float> *boost_scores) {
  hotwords->clear();
  if (boost_scores != nullptr) {
    boost_scores->clear();
  }
  if (bpe_encoder == nullptr &&
      (modeling_unit == "bpe" || modeling_unit == "bbpe" ||
       modeling_unit == "cjkchar+bpe")) {
    SHERPA_ONNX_LOGE(
        "modeling_unit is '%s' but bpe_encoder is nullptr. Please check "
        "that decoding_method is modified_beam_search (the greedy-search "
        "decoders never construct the BPE encoder) and that bpe_vocab is "
        "set. Skipping hotwords.",
        modeling_unit.c_str());
    return false;
  }
  std::vector<std::string> lines;
  std::string line;
  std::string word;
  int32_t line_number = 0;

  while (std::getline(is, line)) {
    ++line_number;
    std::string score;
    std::string phrase;

    std::ostringstream oss;
    std::istringstream iss(line);
    while (iss >> word) {
      switch (word[0]) {
        case ':':  // boosting score for current keyword
          score = word;
          break;
        default:
          if (!score.empty()) {
            SHERPA_ONNX_LOGE(
                "Boosting score should be put after the words/phrase, given "
                "%s.",
                line.c_str());
            return false;
          }
          oss << " " << word;
          break;
      }
    }
    phrase = oss.str();
    if (phrase.empty()) {
      continue;
    } else {
      phrase = phrase.substr(1);
    }
    // A phrase given as tokens from tokens.txt (starting with a word-start
    // piece, e.g. "▁Het zn er") is used as is.
    bool pretokenized = phrase.rfind("\xe2\x96\x81", 0) == 0;
    {
      std::istringstream tiss(phrase);
      std::string w;
      while (pretokenized && tiss >> w) {
        pretokenized = symbol_table.Contains(w);
      }
    }
    std::istringstream piss(phrase);
    oss.clear();
    oss.str("");
    while (piss >> word) {
      if (pretokenized) {
        oss << " " << word;
      } else if (modeling_unit == "cjkchar") {
        for (const auto &w : SplitUtf8(word)) {
          oss << " " << w;
        }
      } else if (modeling_unit == "bpe") {
        for (const auto &bpe : EncodeBpe(word, symbol_table, bpe_encoder)) {
          oss << " " << bpe;
        }
      } else if (modeling_unit == "bbpe") {
        std::vector<std::string> bpes;

        // Match icefall's byte_encode(tokenize_by_CJK_char(text)), which is
        // how bbpe models are trained: each CJK character is a word of its
        // own, and other characters stay together, e.g. "你好HELLO" becomes
        // "你 好 HELLO" before the bytes are mapped.
        const auto &id2token = GetByteBpeTableId2Token();
        std::string tokens;
        bool prev_is_cjk = false;
        for (char32_t cp : Utf8ToUtf32(word)) {
          bool is_cjk = IsCJK(cp);
          if (!tokens.empty() && (is_cjk || prev_is_cjk)) {
            tokens += ' ';
          }
          for (char c : Utf32ToUtf8(cp)) {
            tokens += id2token.at(static_cast<uint8_t>(c));
          }
          prev_is_cjk = is_cjk;
        }

        bpe_encoder->Encode(tokens, &bpes);
        for (const auto &bpe : bpes) {
          oss << " " << bpe;
        }
      } else {
        if (modeling_unit != "cjkchar+bpe") {
          SHERPA_ONNX_LOGE(
              "modeling_unit should be one of bpe, cjkchar or cjkchar+bpe, "
              "given "
              "%s",
              modeling_unit.c_str());
          SHERPA_ONNX_EXIT(-1);
        }
        for (const auto &w : SplitUtf8(word)) {
          if (isalpha(w[0])) {
            for (const auto &bpe : EncodeBpe(w, symbol_table, bpe_encoder)) {
              oss << " " << bpe;
            }
          } else {
            oss << " " << w;
          }
        }
      }
    }
    std::string encoded_phrase = oss.str().substr(1);
    if (ContainsUnknownToken(encoded_phrase)) {
      SHERPA_ONNX_LOGE(
          "Cannot encode hotword on line %d because it contains or encodes to "
          "<unk>: %s. No hotwords will be used.",
          static_cast<int>(line_number), line.c_str());
      return false;
    }
    oss.clear();
    oss.str("");
    oss << encoded_phrase;
    if (!score.empty()) {
      oss << " " << score;
    }
    lines.push_back(oss.str());
  }
  return EncodeBase(lines, symbol_table, hotwords, nullptr, boost_scores,
                    nullptr);
}

bool EncodeKeywords(std::istream &is, const SymbolTable &symbol_table,
                    std::vector<std::vector<int32_t>> *keywords_id,
                    std::vector<std::string> *keywords,
                    std::vector<float> *boost_scores,
                    std::vector<float> *threshold) {
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(is, line)) {
    lines.push_back(line);
  }
  return EncodeBase(lines, symbol_table, keywords_id, keywords, boost_scores,
                    threshold);
}

khg::FloatMatrix PadFeatures(const std::vector<float> &feats, int32_t T,
                             int32_t feat_dim, int32_t pad_left,
                             int32_t pad_right) {
  Eigen::Map<const khg::FloatMatrix> in(feats.data(), T, feat_dim);

  khg::FloatMatrix out(pad_left + T + pad_right, feat_dim);
  out.topRows(pad_left) = in.row(0).replicate(pad_left, 1);
  out.middleRows(pad_left, T) = in;
  out.bottomRows(pad_right) = in.row(T - 1).replicate(pad_right, 1);
  return out;
}

khg::FloatMatrix PadIvector(const khg::FloatVector &ivector,
                            int32_t num_rows) {
  return ivector.transpose().replicate(num_rows, 1);
}

}  // namespace sherpa_onnx
