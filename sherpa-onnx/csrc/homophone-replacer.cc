// sherpa-onnx/csrc/homophone-replacer.cc
//
// Copyright (c)  2025  Xiaomi Corporation

#include "sherpa-onnx/csrc/homophone-replacer.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "kaldifst/csrc/text-normalizer.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/phrase-matcher.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {

bool IsHanOrFullwidthPunct(char32_t cp) {
  // Han ideographs: CJK Unified Ideographs (BMP + Extensions A-I) and
  // CJK Compatibility Ideographs.
  if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
      (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FFFF) ||
      (cp >= 0x30000 && cp <= 0x323AF)) {
    return true;
  }

  // CJK Symbols and Punctuation (excluding U+3000 ideographic space),
  // CJK Compatibility Forms, and Fullwidth ASCII punctuation.
  if ((cp >= 0x3001 && cp <= 0x303F) || (cp >= 0xFE30 && cp <= 0xFE4F) ||
      (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
      (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF60)) {
    return true;
  }

  return false;
}

bool IsAsciiWordChar(char32_t cp) {
  if (cp >= 0x80) {
    return false;
  }

  auto c = static_cast<unsigned char>(cp);
  if (std::isspace(c) != 0) {
    return false;
  }

  if (c != '\'' && std::ispunct(c) != 0) {
    return false;
  }

  return true;
}

std::vector<std::string> SplitTextForHomophoneReplacer(
    const std::string &text) {
  std::u32string u32 = Utf8ToUtf32(text);
  std::vector<std::string> words;
  words.reserve(u32.size());

  size_t n = u32.size();
  size_t i = 0;

  while (i < n) {
    char32_t cp = u32[i];

    if (cp == U' ') {
      size_t j = i + 1;
      while (j < n && u32[j] == U' ') {
        ++j;
      }

      // Drop spaces between Chinese characters or fullwidth punctuation so
      // token-spaced Chinese text still matches multi-character rules, while
      // keeping all other input spaces intact.
      bool between_han_or_punct = i > 0 && j < n &&
                                  IsHanOrFullwidthPunct(u32[i - 1]) &&
                                  IsHanOrFullwidthPunct(u32[j]);
      if (!between_han_or_punct) {
        words.emplace_back(j - i, ' ');
      }

      i = j;
      continue;
    }

    if (IsAsciiWordChar(cp)) {
      size_t j = i + 1;
      while (j < n && IsAsciiWordChar(u32[j])) {
        ++j;
      }

      std::string token;
      token.reserve(j - i);
      for (size_t k = i; k < j; ++k) {
        token.push_back(static_cast<char>(u32[k]));
      }

      words.push_back(std::move(token));
      i = j;
      continue;
    }

    words.push_back(Utf32ToUtf8(cp));
    ++i;
  }

  return words;
}

}  // namespace

void HomophoneReplacerConfig::Register(ParseOptions *po) {
  po->Register("hr-dict-dir", &dict_dir,
               "Not used. You don't need to provide a value for it");

  po->Register("hr-lexicon", &lexicon,
               "Path to lexicon.txt used by HomophoneReplacer.");

  po->Register("hr-rule-fsts", &rule_fsts,
               "Fst files for HomophoneReplacer. If there are multiple, they "
               "are separated by a comma. E.g., a.fst,b.fst,c.fst");
}

// 'exists' resolves a path either against the file system or against a
// resource manager.
template <typename Exists>
static bool ValidateHomophoneReplacerConfig(
    const HomophoneReplacerConfig &config, const Exists &exists) {
  if (!config.dict_dir.empty()) {
    SHERPA_ONNX_LOGE(
        "From sherpa-onnx v1.12.15, you don't need to provide dict_dir for "
        "this model. Ignore it");
  }

  if (!config.lexicon.empty() && !exists(config.lexicon)) {
    SHERPA_ONNX_LOGE("--hr-lexicon: '%s' does not exist",
                     config.lexicon.c_str());
    return false;
  }

  if (!config.rule_fsts.empty()) {
    std::vector<std::string> files;
    SplitStringToVector(config.rule_fsts, ",", false, &files);

    if (files.size() > 1) {
      SHERPA_ONNX_LOGE("Only 1 file is supported now.");
      return false;
    }

    for (const auto &f : files) {
      if (!exists(f)) {
        SHERPA_ONNX_LOGE("Rule fst '%s' does not exist. ", f.c_str());
        return false;
      }
    }
  }

  return true;
}

bool HomophoneReplacerConfig::Validate() const {
  return ValidateHomophoneReplacerConfig(
      *this, [](const std::string &p) -> bool { return FileExists(p); });
}

template <typename Manager>
bool HomophoneReplacerConfig::Validate(Manager *mgr) const {
  return ValidateHomophoneReplacerConfig(
      *this,
      [mgr](const std::string &p) -> bool { return FileExists(mgr, p); });
}

#if __ANDROID_API__ >= 9
template bool HomophoneReplacerConfig::Validate(AAssetManager *mgr) const;
#endif

#if __OHOS__
template bool HomophoneReplacerConfig::Validate(
    NativeResourceManager *mgr) const;
#endif

std::string HomophoneReplacerConfig::ToString() const {
  std::ostringstream os;

  os << "HomophoneReplacerConfig(";
  os << "lexicon=\"" << lexicon << "\", ";
  os << "rule_fsts=\"" << rule_fsts << "\")";

  return os.str();
}

class HomophoneReplacer::Impl {
 public:
  explicit Impl(const HomophoneReplacerConfig &config) : config_(config) {
    {
      auto is = OpenInputFile(config.lexicon);
      InitLexicon(is);
    }

    if (!config.rule_fsts.empty()) {
      std::vector<std::string> files;
      SplitStringToVector(config.rule_fsts, ",", false, &files);
      replacer_list_.reserve(files.size());
      for (const auto &f : files) {
        if (config_.debug) {
          SHERPA_ONNX_LOGE("hr rule fst: %s", f.c_str());
        }
        replacer_list_.push_back(std::make_unique<kaldifst::TextNormalizer>(f));
      }
    }
  }

  template <typename Manager>
  Impl(Manager *mgr, const HomophoneReplacerConfig &config) : config_(config) {
    {
      auto buf = ReadFile(mgr, config.lexicon);

      std::istringstream is(std::string(buf.data(), buf.size()));
      InitLexicon(is);
    }

    if (!config.rule_fsts.empty()) {
      std::vector<std::string> files;
      SplitStringToVector(config.rule_fsts, ",", false, &files);
      replacer_list_.reserve(files.size());
      for (const auto &f : files) {
        if (config_.debug) {
          SHERPA_ONNX_LOGE("hr rule fst: %s", f.c_str());
        }
        auto buf = ReadFile(mgr, f);
        std::istringstream is(std::string(buf.data(), buf.size()));
        replacer_list_.push_back(
            std::make_unique<kaldifst::TextNormalizer>(is));
      }
    }
  }

  std::string Apply(const std::string &text) const {
    std::string ans;

    if (text.empty()) {
      return ans;
    }

    std::string sanitized = RemoveInvalidUtf8Sequences(text);
    if (sanitized.empty()) {
      return ans;
    }

    std::vector<std::string> words = SplitTextForHomophoneReplacer(sanitized);

    if (config_.debug) {
#if __OHOS__
      SHERPA_ONNX_LOGE("Input text: '%{public}s'", text.c_str());
#else
      SHERPA_ONNX_LOGE("Input text: '%s'", text.c_str());
#endif
      std::ostringstream os;
      os << "After splitting into UTF8: ";
      std::string sep;
      for (const auto &w : words) {
        os << sep << w;
        sep = "_";
      }

#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s", os.str().c_str());
#endif
    }

    // convert words to pronunciations
    std::vector<std::string> current_words;
    std::vector<std::string> current_pronunciations;

    PhraseMatcher matcher(&all_words_, words, config_.debug);

    for (const std::string &w : matcher) {
      if (w.size() < 3 ||
          reinterpret_cast<const uint8_t *>(w.data())[0] < 128) {
        if (!current_words.empty()) {
          ans += ApplyImpl(current_words, current_pronunciations);
          current_words.clear();
          current_pronunciations.clear();
        }
        ans += w;
        continue;
      }

      auto p = ConvertWordToPronunciation(w);
      if (config_.debug) {
        SHERPA_ONNX_LOGE("%s %s", w.c_str(), p.c_str());
      }

      current_words.push_back(w);
      current_pronunciations.push_back(std::move(p));
    }  // for (const std::string &w : matcher) {

    if (!current_words.empty()) {
      ans += ApplyImpl(current_words, current_pronunciations);
    }

    if (config_.debug) {
      SHERPA_ONNX_LOGE("Output text: '%s'", ans.c_str());
    }

    return ans;
  }

 private:
  std::string ApplyImpl(const std::vector<std::string> &words,
                        const std::vector<std::string> &pronunciations) const {
    std::string ans;
    for (const auto &r : replacer_list_) {
      ans = r->Normalize(words, pronunciations);
      // TODO(fangjun): We support only 1 rule fst at present.
      break;
    }
    return ans;
  }
  std::string ConvertWordToPronunciation(const std::string &word) const {
    if (word2pron_.count(word)) {
      return word2pron_.at(word);
    }

    if (word.size() <= 3) {
      // not a Chinese character
      return word;
    }

    std::vector<std::string> words = SplitUtf8(word);
    std::string ans;
    for (const auto &w : words) {
      if (word2pron_.count(w)) {
        ans.append(word2pron_.at(w));
      } else {
        ans.append(w);
      }
    }

    return ans;
  }

  void InitLexicon(std::istream &is) {
    std::string word;
    std::string pron;
    std::string p;

    std::string line;
    int32_t line_num = 0;
    int32_t num_warn = 0;
    while (std::getline(is, line)) {
      ++line_num;
      std::istringstream iss(line);

      pron.clear();
      iss >> word;
      ToLowerCase(&word);

      if (word2pron_.count(word)) {
        num_warn += 1;
        if (num_warn < 10) {
          SHERPA_ONNX_LOGE("Duplicated word: %s at line %d:%s. Ignore it.",
                           word.c_str(), line_num, line.c_str());
        }
        continue;
      }

      while (iss >> p) {
        if (p.back() > '4') {
          p.push_back('1');
        }
        pron.append(p);
      }

      if (pron.empty()) {
        SHERPA_ONNX_LOGE(
            "Empty pronunciation for word '%s' at line %d:%s. Ignore it.",
            word.c_str(), line_num, line.c_str());
        continue;
      }

      word2pron_.insert({std::move(word), std::move(pron)});
    }

    for (const auto &[key, _] : word2pron_) {
      all_words_.insert(key);
    }
  }

 private:
  HomophoneReplacerConfig config_;
  std::vector<std::unique_ptr<kaldifst::TextNormalizer>> replacer_list_;
  std::unordered_map<std::string, std::string> word2pron_;
  std::unordered_set<std::string> all_words_;
};

HomophoneReplacer::HomophoneReplacer(const HomophoneReplacerConfig &config)
    : impl_(std::make_unique<Impl>(config)) {}

template <typename Manager>
HomophoneReplacer::HomophoneReplacer(Manager *mgr,
                                     const HomophoneReplacerConfig &config)
    : impl_(std::make_unique<Impl>(mgr, config)) {}

HomophoneReplacer::~HomophoneReplacer() = default;

std::string HomophoneReplacer::Apply(const std::string &text) const {
  return RemoveInvalidUtf8Sequences(impl_->Apply(text));
}

#if __ANDROID_API__ >= 9
template HomophoneReplacer::HomophoneReplacer(
    AAssetManager *mgr, const HomophoneReplacerConfig &config);
#endif

#if __OHOS__
template HomophoneReplacer::HomophoneReplacer(
    NativeResourceManager *mgr, const HomophoneReplacerConfig &config);
#endif

}  // namespace sherpa_onnx
