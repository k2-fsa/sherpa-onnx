// sherpa-onnx/csrc/text-utils.cc
//
// Copyright 2009-2011  Saarland University;  Microsoft Corporation
// Copyright      2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/text-utils.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "utf8proc.h"  // NOLINT

#if defined(_WIN32)
#include <Windows.h>
#endif

#include "sherpa-onnx/csrc/macros.h"

// This file is copied/modified from
// https://github.com/kaldi-asr/kaldi/blob/master/src/util/text-utils.cc

namespace sherpa_onnx {

std::string QuoteJsonString(const std::string &text) {
  constexpr char hex[] = "0123456789abcdef";
  std::string ans;
  ans.reserve(text.size() + 2);
  ans.push_back('"');
  for (unsigned char c : text) {
    switch (c) {
      case '"':
        ans += "\\\"";
        break;
      case '\\':
        ans += "\\\\";
        break;
      case '\b':
        ans += "\\b";
        break;
      case '\f':
        ans += "\\f";
        break;
      case '\n':
        ans += "\\n";
        break;
      case '\r':
        ans += "\\r";
        break;
      case '\t':
        ans += "\\t";
        break;
      default:
        if (c < 0x20) {
          ans += "\\u00";
          ans.push_back(hex[c >> 4]);
          ans.push_back(hex[c & 0xf]);
        } else {
          ans.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  ans.push_back('"');
  return ans;
}

namespace {

// copied from kaldi/src/util/text-util.cc
template <class T>
class NumberIstream {
 public:
  explicit NumberIstream(std::istream &i) : in_(i) {}

  NumberIstream &operator>>(T &x) {
    if (!in_.good()) return *this;
    in_ >> x;
    if (!in_.fail() && RemainderIsOnlySpaces()) return *this;
    return ParseOnFail(&x);
  }

 private:
  std::istream &in_;

  bool RemainderIsOnlySpaces() {
    if (in_.tellg() != std::istream::pos_type(-1)) {
      std::string rem;
      in_ >> rem;

      if (rem.find_first_not_of(' ') != std::string::npos) {
        // there is not only spaces
        return false;
      }
    }

    in_.clear();
    return true;
  }

  NumberIstream &ParseOnFail(T *x) {
    std::string str;
    in_.clear();
    in_.seekg(0);
    // If the stream is broken even before trying
    // to read from it or if there are many tokens,
    // it's pointless to try.
    if (!(in_ >> str) || !RemainderIsOnlySpaces()) {
      in_.setstate(std::ios_base::failbit);
      return *this;
    }

    std::unordered_map<std::string, T> inf_nan_map;
    // we'll keep just uppercase values.
    inf_nan_map["INF"] = std::numeric_limits<T>::infinity();
    inf_nan_map["+INF"] = std::numeric_limits<T>::infinity();
    inf_nan_map["-INF"] = -std::numeric_limits<T>::infinity();
    inf_nan_map["INFINITY"] = std::numeric_limits<T>::infinity();
    inf_nan_map["+INFINITY"] = std::numeric_limits<T>::infinity();
    inf_nan_map["-INFINITY"] = -std::numeric_limits<T>::infinity();
    inf_nan_map["NAN"] = std::numeric_limits<T>::quiet_NaN();
    inf_nan_map["+NAN"] = std::numeric_limits<T>::quiet_NaN();
    inf_nan_map["-NAN"] = -std::numeric_limits<T>::quiet_NaN();
    // MSVC
    inf_nan_map["1.#INF"] = std::numeric_limits<T>::infinity();
    inf_nan_map["-1.#INF"] = -std::numeric_limits<T>::infinity();
    inf_nan_map["1.#QNAN"] = std::numeric_limits<T>::quiet_NaN();
    inf_nan_map["-1.#QNAN"] = -std::numeric_limits<T>::quiet_NaN();

    std::transform(str.begin(), str.end(), str.begin(), ::toupper);

    if (inf_nan_map.find(str) != inf_nan_map.end()) {
      *x = inf_nan_map[str];
    } else {
      in_.setstate(std::ios_base::failbit);
    }

    return *this;
  }
};

}  // namespace

/// ConvertStringToReal converts a string into either float or double
/// and returns false if there was any kind of problem (i.e. the string
/// was not a floating point number or contained extra non-whitespace junk).
/// Be careful- this function will successfully read inf's or nan's.
template <typename T>
bool ConvertStringToReal(const std::string &str, T *out) {
  std::istringstream iss(str);

  NumberIstream<T> i(iss);

  i >> *out;

  if (iss.fail()) {
    // Number conversion failed.
    return false;
  }

  return true;
}

template bool ConvertStringToReal<float>(const std::string &str, float *out);

template bool ConvertStringToReal<double>(const std::string &str, double *out);

void SplitStringToVector(const std::string &full, const char *delim,
                         bool omit_empty_strings,
                         std::vector<std::string> *out) {
  size_t start = 0, found = 0, end = full.size();
  out->clear();
  while (found != std::string::npos) {
    found = full.find_first_of(delim, start);
    // start != end condition is for when the delimiter is at the end
    if (!omit_empty_strings || (found != start && start != end))
      out->push_back(full.substr(start, found - start));
    start = found + 1;
  }
}

std::string Trim(const std::string &str) {
  size_t start = 0;
  while (start < str.size() &&
         std::isspace(static_cast<unsigned char>(str[start]))) {
    start++;
  }
  size_t end = str.size();
  while (end > start &&
         std::isspace(static_cast<unsigned char>(str[end - 1]))) {
    end--;
  }
  return str.substr(start, end - start);
}

std::vector<std::string> SplitStringAndTrim(const std::string &str,
                                            char delim) {
  std::vector<std::string> result;
  std::string delim_str(1, delim);
  SplitStringToVector(str, delim_str.c_str(), true, &result);
  // Trim whitespace from each part
  for (auto &part : result) {
    part = Trim(part);
  }
  // Remove empty strings after trimming
  result.erase(std::remove_if(result.begin(), result.end(),
                              [](const std::string &s) { return s.empty(); }),
               result.end());
  return result;
}

template <class F>
bool SplitStringToFloats(const std::string &full, const char *delim,
                         bool omit_empty_strings,  // typically false
                         std::vector<F> *out) {
  assert(out != nullptr);
  if (*(full.c_str()) == '\0') {
    out->clear();
    return true;
  }
  std::vector<std::string> split;
  SplitStringToVector(full, delim, omit_empty_strings, &split);
  out->resize(split.size());
  for (size_t i = 0; i < split.size(); ++i) {
    // assume atof never fails
    F f = 0;
    if (!ConvertStringToReal(split[i], &f)) return false;
    (*out)[i] = f;
  }
  return true;
}

// Instantiate the template above for float and double.
template bool SplitStringToFloats(const std::string &full, const char *delim,
                                  bool omit_empty_strings,
                                  std::vector<float> *out);
template bool SplitStringToFloats(const std::string &full, const char *delim,
                                  bool omit_empty_strings,
                                  std::vector<double> *out);

static bool IsPunct(char c) { return c != '\'' && std::ispunct(c); }
static bool IsGermanUmlaut(const std::string &word) {
  // ä 0xC3 0xA4
  // ö 0xC3 0xB6
  // ü 0xC3 0xBC
  // Ä 0xC3 0x84
  // Ö 0xC3 0x96
  // Ü 0xC3 0x9C
  // ß 0xC3 0x9F

  if (word.size() != 2 || static_cast<uint8_t>(word[0]) != 0xc3) {
    return false;
  }

  auto c = static_cast<uint8_t>(word[1]);
  if (c == 0xa4 || c == 0xb6 || c == 0xbc || c == 0x84 || c == 0x96 ||
      c == 0x9c || c == 0x9f) {
    return true;
  }

  return false;
}

// see https://www.tandem.net/blog/spanish-accents
// https://www.compart.com/en/unicode/U+00DC
static bool IsSpanishDiacritic(const std::string &word) {
  // á 0xC3 0xA1
  // é 0xC3 0xA9
  // í 0xC3 0xAD
  // ó 0xC3 0xB3
  // ú 0xC3 0xBA
  // ü 0xC3 0xBC
  // ñ 0xC3 0xB1
  //
  // uppercase
  //
  // Á 0xC3 0x81
  // É 0xC3 0x89
  // Í 0xC3 0x8D
  // Ó 0xC3 0x93
  // Ú 0xC3 0x9A
  // Ü 0xC3 0x9C
  // Ñ 0xC3 0x91

  if (word.size() != 2 || static_cast<uint8_t>(word[0]) != 0xc3) {
    return false;
  }

  auto c = static_cast<uint8_t>(word[1]);
  if (c == 0xa1 || c == 0xa9 || c == 0xad || c == 0xb3 || c == 0xba ||
      c == 0xbc || c == 0xb1 || c == 0x81 || c == 0x89 || c == 0x8d ||
      c == 0x93 || c == 0x9a || c == 0x9c || c == 0x91) {
    return true;
  }

  return false;
}

// see https://www.busuu.com/en/french/accent-marks
static bool IsFrenchDiacritic(const std::string &word) {
  // acute accent
  // é 0xC3 0xA9
  //
  // grave accent
  // à 0xC3 0xA0
  // è 0xC3 0xA8
  // ù 0xC3 0xB9
  //
  // cedilla
  // ç 0xC3 0xA7
  //
  // circumflex
  // â 0xC3 0xA2
  // ê 0xC3 0xAA
  // î 0xC3 0xAE
  // ô 0xC3 0xB4
  // û 0xC3 0xBB
  //
  // trema
  // ë 0xC3 0xAB
  // ï 0xC3 0xAF
  // ü 0xC3 0xBC
  //
  // É 0xC3 0x89
  //
  // À 0xC3 0x80
  // È 0xC3 0x88
  // Ù 0xC3 0x99
  // Ç 0xC3 0x87
  // Â 0xC3 0x82
  // Ê 0xC3 0x8A
  // Î 0xC3 0x8E
  // Ô 0xC3 0x94
  // Û 0xC3 0x9B
  // Ë 0xC3 0x8B
  // Ï 0xC3 0x8F
  // Ü 0xC3 0x9C

  if (word.size() != 2 || static_cast<uint8_t>(word[0]) != 0xc3) {
    return false;
  }

  auto c = static_cast<uint8_t>(word[1]);
  if (c == 0xa9 || c == 0xa0 || c == 0xa8 || c == 0xb9 || c == 0xa7 ||
      c == 0xa2 || c == 0xaa || c == 0xae || c == 0xb4 || c == 0xbb ||
      c == 0xab || c == 0xaf || c == 0xbc || c == 0x89 || c == 0x80 ||
      c == 0x88 || c == 0x99 || c == 0x87 || c == 0x82 || c == 0x8a ||
      c == 0x8e || c == 0x94 || c == 0x9b || c == 0x8b || c == 0x8f ||
      c == 0x9c) {
    return true;
  }
  return false;
}

// Letters that the Latin orthographies of Senegal's national languages
// (Wolof, Pulaar, Serer, Mandinka, Soninke, Joola) add to ASCII and that the
// German, Spanish and French lists above do not already cover. Without them,
// MergeCharactersIntoWords() treats the letter as a word separator, so a word
// such as the Wolof "kamiyoŋ" is cut into "kamiyo" and "ŋ" and the pieces are
// dropped as OOV.
//
// ŋ U+014B 0xC5 0x8B   Ŋ U+014A 0xC5 0x8A
// ƴ U+01B4 0xC6 0xB4   Ƴ U+01B3 0xC6 0xB3
// ɓ U+0253 0xC9 0x93   Ɓ U+0181 0xC6 0x81
// ɔ U+0254 0xC9 0x94   Ɔ U+0186 0xC6 0x86
// ɗ U+0257 0xC9 0x97   Ɗ U+018A 0xC6 0x8A
// ɛ U+025B 0xC9 0x9B   Ɛ U+0190 0xC6 0x90
// ɲ U+0272 0xC9 0xB2   Ɲ U+019D 0xC6 0x9D
//
// (à é ë ñ ó, also used by these languages, are already accepted as French
// or Spanish letters.)
static bool IsSenegaleseLetter(const std::string &word) {
  if (word.size() != 2) {
    return false;
  }

  auto c0 = static_cast<uint8_t>(word[0]);
  auto c1 = static_cast<uint8_t>(word[1]);

  switch (c0) {
    case 0xc5:  // ŋ Ŋ
      return c1 == 0x8b || c1 == 0x8a;
    case 0xc6:  // Ƴ ƴ Ɓ Ɔ Ɗ Ɛ Ɲ
      return c1 == 0xb3 || c1 == 0xb4 || c1 == 0x81 || c1 == 0x86 ||
             c1 == 0x8a || c1 == 0x90 || c1 == 0x9d;
    case 0xc9:  // ɓ ɔ ɗ ɛ ɲ
      return c1 == 0x93 || c1 == 0x94 || c1 == 0x97 || c1 == 0x9b ||
             c1 == 0xb2;
    default:
      return false;
  }
}

static bool IsSpecial(const std::string &w) {
  bool ans = IsGermanUmlaut(w) || IsSpanishDiacritic(w) ||
             IsFrenchDiacritic(w) || IsSenegaleseLetter(w);

  // for french d’impossible
  // ’ 0xE2 0x80 0x99
  bool ans2 = false;
  if (w.size() == 3) {
    auto c0 = static_cast<uint8_t>(w[0]);
    auto c1 = static_cast<uint8_t>(w[1]);
    auto c2 = static_cast<uint8_t>(w[2]);
    if (c0 == 0xe2 && c1 == 0x80 && c2 == 0x99) {
      ans2 = true;
    }
  }

  return ans || ans2;
}

static std::vector<std::string> MergeCharactersIntoWords(
    const std::vector<std::string> &words) {
  std::vector<std::string> ans;

  int32_t n = static_cast<int32_t>(words.size());
  int32_t i = 0;
  int32_t prev = -1;

  while (i < n) {
    const auto &w = words[i];
    if (w.size() >= 3 || (w.size() == 2 && !IsSpecial(w)) ||
        (w.size() == 1 &&
         (IsPunct(w[0]) || std::isspace(static_cast<uint8_t>(w[0]))))) {
      if (prev != -1) {
        std::string t;
        for (; prev < i; ++prev) {
          t.append(words[prev]);
        }
        prev = -1;
        ans.push_back(std::move(t));
      }

      if (!std::isspace(static_cast<uint8_t>(w[0]))) {
        ans.push_back(w);
      }
      ++i;
      continue;
    }

    // e.g., öffnen
    if (w.size() == 1 || (w.size() == 2 && IsSpecial(w))) {
      if (prev == -1) {
        prev = i;
      }
      ++i;
      continue;
    }

    SHERPA_ONNX_LOGE("Ignore %s", w.c_str());
    ++i;
  }

  if (prev != -1) {
    std::string t;
    for (; prev < i; ++prev) {
      t.append(words[prev]);
    }
    ans.push_back(std::move(t));
  }

  return ans;
}

std::vector<std::string> SplitUtf8(const std::string &text) {
  const uint8_t *begin = reinterpret_cast<const uint8_t *>(text.c_str());
  const uint8_t *end = begin + text.size();

  // Note that English words are split into single characters.
  // We need to invoke MergeCharactersIntoWords() to merge them
  std::vector<std::string> ans;

  auto start = begin;
  while (start < end) {
    uint8_t c = *start;
    uint8_t i = 0x80;
    int32_t num_bytes = 0;

    // see
    // https://en.wikipedia.org/wiki/UTF-8
    for (; c & i; i >>= 1) {
      ++num_bytes;
    }

    if (num_bytes == 0) {
      // this is an ascii
      ans.emplace_back(reinterpret_cast<const char *>(start), 1);
      ++start;
    } else if (2 <= num_bytes && num_bytes <= 4 && num_bytes <= end - start) {
      ans.emplace_back(reinterpret_cast<const char *>(start), num_bytes);
      start += num_bytes;
    } else {
      SHERPA_ONNX_LOGE("Invalid byte at position: %d",
                       static_cast<int32_t>(start - begin));
      // skip this byte
      ++start;
    }
  }

  return MergeCharactersIntoWords(ans);
}

// Unicode handling is delegated to utf8proc (see cmake/utf8proc.cmake) so we
// do not maintain case or composition tables ourselves.

char32_t ToSimpleLower(char32_t cp) {
  return static_cast<char32_t>(
      utf8proc_tolower(static_cast<utf8proc_int32_t>(cp)));
}

bool IsLexiconWordChar(char32_t cp) {
  switch (utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
      return true;
    default:
      return false;
  }
}

std::string NormalizeNfc(const std::string &s) {
  utf8proc_uint8_t *out =
      utf8proc_NFC(reinterpret_cast<const utf8proc_uint8_t *>(s.c_str()));
  if (out == nullptr) return s;
  std::string result(reinterpret_cast<const char *>(out));
  // Must go through utf8proc_free, not std::free: utf8proc allocates from the
  // C library it is linked against, which on Windows can be a different CRT
  // than the one this translation unit uses.
  utf8proc_free(out);
  return result;
}

bool NormalizeNfc(std::u32string *s) {
  std::string before = Utf32ToUtf8(*s);
  std::string after = NormalizeNfc(before);
  if (after == before) return false;
  *s = Utf8ToUtf32(after);
  return true;
}

std::string ToLowerCase(const std::string &s) {
  std::u32string u32 = Utf8ToUtf32(s);
  for (auto &c : u32) c = ToSimpleLower(c);
  return Utf32ToUtf8(u32);
}

void ToLowerCase(std::string *in_out) {
  // Deliberately byte-wise, as before. This overload is used by the legacy
  // lexicon loaders (CharacterLexicon, HomophoneReplacer, Lexicon, MeloTts,
  // the NeMo transducer model) whose lookup paths do not apply Unicode
  // lowercasing, so making it Unicode-aware would store `Ａ` as `ａ` and then
  // fail to match an unchanged `Ａ` query. The TTS key transform goes through
  // NormalizeLexiconKey(), which uses the Unicode-aware string overload.
  std::transform(in_out->begin(), in_out->end(), in_out->begin(),
                 [](unsigned char c) { return std::tolower(c); });
}

std::string NormalizeLexiconKey(const std::string &s) {
  // NFC -> lowercase -> NFC. The trailing NFC matters: lowercasing can leave a
  // decomposed sequence that only composes afterwards (J + U+030C lowercases
  // to j + U+030C, which then composes to U+01F0 and matches a `ǰ` lexicon
  // key). The leading NFC keeps the already-composed cases working.
  std::u32string key = Utf8ToUtf32(NormalizeNfc(ToLowerCase(NormalizeNfc(s))));

  // Phones, word processors and web pages write the apostrophe of don't as
  // U+2019, while lexicons contain the ASCII one.
  std::replace(key.begin(), key.end(), static_cast<char32_t>(0x2019), U'\'');
  return Utf32ToUtf8(key);
}

int32_t CountLexiconPhraseWords(const std::string &key) {
  // Upper bound on the number of lookup tokens a key can consume.
  //
  // Kokoro, Kitten and Matcha keep spaces and punctuation as tokens of their
  // own, and those consume `len` in the longest-match loop, so they must be
  // counted. A key like "new   york" needs three tokens there, and an
  // under-estimate silently loses the phrase because the longer candidate is
  // never tried. VITS drops spaces and splits on punctuation, so this
  // over-estimates for it -- harmless, since every caller clamps with `n - i`.
  std::u32string u32 = Utf8ToUtf32(key);
  int32_t count = 0;
  bool in_run = false;
  for (char32_t cp : u32) {
    if (IsLexiconWordChar(cp) && !IsCJK(cp)) {
      // part of a plain word run
      if (!in_run) {
        in_run = true;
        ++count;
      }
    } else {
      // CJK: one token per character. Space or punctuation: one token each.
      in_run = false;
      ++count;
    }
  }
  return count;
}

std::vector<LexiconPiece> SplitLexiconPieces(
    const std::u32string &core, bool split_at_apostrophe /*= true*/) {
  std::vector<LexiconPiece> pieces;
  std::u32string piece;
  // A boundary belongs before the first piece, and before any piece that
  // follows a separator other than a hyphen.
  bool pending_boundary = true;

  for (std::size_t k = 0; k <= core.size(); ++k) {
    bool is_word =
        (k < core.size()) && (IsLexiconWordChar(core[k]) ||
                              (!split_at_apostrophe && core[k] == U'\''));
    if (is_word) {
      piece.push_back(core[k]);
      continue;
    }

    if (!piece.empty()) {
      pieces.push_back({Utf32ToUtf8(piece), pending_boundary});
      piece.clear();
      pending_boundary = false;
    }

    if (k < core.size() && core[k] != U'-') {
      pending_boundary = true;
    }
  }
  return pieces;
}

std::vector<bool> AssignLexiconPieceBoundaries(
    const std::vector<bool> &needs_boundary, const std::vector<bool> &found) {
  std::vector<bool> out(needs_boundary.size(), false);
  bool pending = false;
  for (std::size_t i = 0; i < needs_boundary.size(); ++i) {
    if (needs_boundary[i]) pending = true;
    if (!found[i]) continue;
    out[i] = pending;
    pending = false;
  }
  return out;
}

// Return the phonemes of an English ending, e.g. of s in John's, for a word
// whose last phoneme is |last|. Return an empty vector for other endings.
static std::vector<std::string> GetEndingPhonemes(const std::string &ending,
                                                  const std::string &last) {
  if (ending == "s") {
    if (last == "s" || last == "z" || last == "ʃ" || last == "ʒ" ||
        last == "ʧ" || last == "ʤ") {
      return {"ɪ", "z"};  // boss's
    }

    if (last == "p" || last == "t" || last == "k" || last == "f" ||
        last == "θ" || last == "x") {
      return {"s"};  // Kate's
    }

    return {"z"};  // John's
  }

  if (ending == "d") {
    if (last == "t" || last == "d") {
      return {"ɪ", "d"};  // that'd
    }

    return {"d"};  // who'd
  }

  if (ending == "ll") {
    return {"ə", "l"};  // that'll
  }

  if (ending == "re") {
    return {"ə", "ɹ"};  // what're
  }

  if (ending == "ve") {
    return {"ə", "v"};  // could've
  }

  return {};
}

// Look up |word|, then |word| without its English endings and, if
// |split_at_apostrophe| is true, the parts between its apostrophes.
//
// |word| must be normalized with NormalizeLexiconKey().
static std::vector<std::string> LookupWordWithoutEndings(
    std::u32string word,
    const std::unordered_map<std::string, std::vector<std::string>> &lexicon,
    bool split_at_apostrophe, bool debug) {
  // wouldn't've has two endings if wouldn't is not in the lexicon
  constexpr std::size_t kMaxEndings = 2;

  std::vector<std::string> ans;
  std::vector<std::string> endings;

  while (true) {
    while (!word.empty() && word.back() == U'\'') {
      word.pop_back();
    }
    word.erase(0, word.find_first_not_of(U'\''));

    std::string key = Utf32ToUtf8(word);
    auto it = lexicon.find(key);
    if (it != lexicon.end()) {
      if (debug) {
        std::string phones_str;
        for (const auto &p : it->second) {
          phones_str += p + " ";
        }
        SHERPA_ONNX_LOGE("Lexicon matched: '%s' -> '%s'", key.c_str(),
                         phones_str.c_str());
      }

      ans = it->second;
      break;
    }

    std::size_t apostrophe = word.rfind(U'\'');
    if (apostrophe == std::u32string::npos) {
      break;
    }

    std::string ending = Utf32ToUtf8(word.substr(apostrophe + 1));
    if (GetEndingPhonemes(ending, "").empty()) {
      break;
    }

    if (endings.size() == kMaxEndings) {
      return {};
    }

    endings.push_back(std::move(ending));
    word.resize(apostrophe);
  }

  if (ans.empty() && split_at_apostrophe) {
    auto pieces = SplitLexiconPieces(word);
    for (const auto &piece : pieces) {
      auto it = lexicon.find(piece.text);
      if (pieces.size() < 2 || it == lexicon.end()) {
        // Do not speak only the d of d'Artagnan.
        return {};
      }

      if (!ans.empty()) {
        ans.emplace_back(" ");
      }
      ans.insert(ans.end(), it->second.begin(), it->second.end());
    }
  }

  if (ans.empty()) {
    return {};
  }

  for (auto it = endings.rbegin(); it != endings.rend(); ++it) {
    for (auto &p : GetEndingPhonemes(*it, ans.back())) {
      ans.push_back(std::move(p));
    }
  }

  return ans;
}

std::vector<std::string> LookupWordParts(
    const std::string &word,
    const std::unordered_map<std::string, std::vector<std::string>> &lexicon,
    bool debug) {
  std::u32string core = Utf8ToUtf32(NormalizeLexiconKey(word));

  while (!core.empty() && !IsLexiconWordChar(core.back())) {
    core.pop_back();
  }

  auto first = std::find_if(core.begin(), core.end(), IsLexiconWordChar);
  core.erase(core.begin(), first);

  if (core.empty()) {
    SHERPA_ONNX_LOGE("OOV word skipped: '%s'", word.c_str());
    return {};
  }

  auto ans = LookupWordWithoutEndings(core, lexicon, false, debug);
  if (!ans.empty()) {
    return ans;
  }

  // Keep the apostrophes here, so that the don't in don't-care is found.
  auto pieces = SplitLexiconPieces(core, false);

  std::vector<std::vector<std::string>> phonemes;
  std::vector<bool> needs_boundary;
  std::vector<bool> found;

  for (const auto &piece : pieces) {
    phonemes.push_back(LookupWordWithoutEndings(Utf8ToUtf32(piece.text),
                                                lexicon, true, debug));
    needs_boundary.push_back(piece.needs_boundary);
    found.push_back(!phonemes.back().empty());

    if (!found.back()) {
      SHERPA_ONNX_LOGE("OOV word skipped: '%s'", piece.text.c_str());
    }
  }

  auto boundaries = AssignLexiconPieceBoundaries(needs_boundary, found);
  for (std::size_t i = 0; i < phonemes.size(); ++i) {
    if (boundaries[i] && !ans.empty()) {
      ans.emplace_back(" ");
    }
    ans.insert(ans.end(), phonemes[i].begin(), phonemes[i].end());
  }

  return ans;
}

static inline bool InRange(uint8_t x, uint8_t low, uint8_t high) {
  return low <= x && x <= high;
}

/*
Please see
https://stackoverflow.com/questions/6555015/check-for-invalid-utf8

Table 3-7. Well-Formed UTF-8 Byte Sequences

Code Points        First Byte Second Byte Third Byte Fourth Byte
U+0000..U+007F     00..7F
U+0080..U+07FF     C2..DF     80..BF
U+0800..U+0FFF     E0         A0..BF      80..BF
U+1000..U+CFFF     E1..EC     80..BF      80..BF
U+D000..U+D7FF     ED         80..9F      80..BF
U+E000..U+FFFF     EE..EF     80..BF      80..BF
U+10000..U+3FFFF   F0         90..BF      80..BF     80..BF
U+40000..U+FFFFF   F1..F3     80..BF      80..BF     80..BF
U+100000..U+10FFFF F4         80..8F      80..BF     80..BF
 */
std::string RemoveInvalidUtf8Sequences(const std::string &text,
                                       bool show_debug_msg /*= false*/) {
  int32_t n = static_cast<int32_t>(text.size());

  std::string ans;
  ans.reserve(n);

  int32_t i = 0;
  const uint8_t *p = reinterpret_cast<const uint8_t *>(text.data());
  while (i < n) {
    if (p[i] <= 0x7f) {
      ans.append(text, i, 1);
      i += 1;
      continue;
    }

    if (InRange(p[i], 0xc2, 0xdf) && i + 1 < n &&
        InRange(p[i + 1], 0x80, 0xbf)) {
      ans.append(text, i, 2);
      i += 2;
      continue;
    }

    if (p[i] == 0xe0 && i + 2 < n && InRange(p[i + 1], 0xa0, 0xbf) &&
        InRange(p[i + 2], 0x80, 0xbf)) {
      ans.append(text, i, 3);
      i += 3;
      continue;
    }

    if (InRange(p[i], 0xe1, 0xec) && i + 2 < n &&
        InRange(p[i + 1], 0x80, 0xbf) && InRange(p[i + 2], 0x80, 0xbf)) {
      ans.append(text, i, 3);
      i += 3;
      continue;
    }

    if (p[i] == 0xed && i + 2 < n && InRange(p[i + 1], 0x80, 0x9f) &&
        InRange(p[i + 2], 0x80, 0xbf)) {
      ans.append(text, i, 3);
      i += 3;
      continue;
    }

    if (InRange(p[i], 0xee, 0xef) && i + 2 < n &&
        InRange(p[i + 1], 0x80, 0xbf) && InRange(p[i + 2], 0x80, 0xbf)) {
      ans.append(text, i, 3);
      i += 3;
      continue;
    }

    if (p[i] == 0xf0 && i + 3 < n && InRange(p[i + 1], 0x90, 0xbf) &&
        InRange(p[i + 2], 0x80, 0xbf) && InRange(p[i + 3], 0x80, 0xbf)) {
      ans.append(text, i, 4);
      i += 4;
      continue;
    }

    if (InRange(p[i], 0xf1, 0xf3) && i + 3 < n &&
        InRange(p[i + 1], 0x80, 0xbf) && InRange(p[i + 2], 0x80, 0xbf) &&
        InRange(p[i + 3], 0x80, 0xbf)) {
      ans.append(text, i, 4);
      i += 4;
      continue;
    }

    if (p[i] == 0xf4 && i + 3 < n && InRange(p[i + 1], 0x80, 0x8f) &&
        InRange(p[i + 2], 0x80, 0xbf) && InRange(p[i + 3], 0x80, 0xbf)) {
      ans.append(text, i, 4);
      i += 4;
      continue;
    }

    if (show_debug_msg) {
      SHERPA_ONNX_LOGE("Ignore invalid utf8 sequence at pos: %d, value: %02x",
                       i, p[i]);
    }

    i += 1;
  }

  return ans;
}

bool IsUtf8(const std::string &text) {
  int32_t n = static_cast<int32_t>(text.size());
  int32_t i = 0;
  const uint8_t *p = reinterpret_cast<const uint8_t *>(text.data());
  while (i < n) {
    if (p[i] <= 0x7f) {
      i += 1;
      continue;
    }

    if (InRange(p[i], 0xc2, 0xdf) && i + 1 < n &&
        InRange(p[i + 1], 0x80, 0xbf)) {
      i += 2;
      continue;
    }

    if (p[i] == 0xe0 && i + 2 < n && InRange(p[i + 1], 0xa0, 0xbf) &&
        InRange(p[i + 2], 0x80, 0xbf)) {
      i += 3;
      continue;
    }

    if (InRange(p[i], 0xe1, 0xec) && i + 2 < n &&
        InRange(p[i + 1], 0x80, 0xbf) && InRange(p[i + 2], 0x80, 0xbf)) {
      i += 3;
      continue;
    }

    if (p[i] == 0xed && i + 2 < n && InRange(p[i + 1], 0x80, 0x9f) &&
        InRange(p[i + 2], 0x80, 0xbf)) {
      i += 3;
      continue;
    }

    if (InRange(p[i], 0xee, 0xef) && i + 2 < n &&
        InRange(p[i + 1], 0x80, 0xbf) && InRange(p[i + 2], 0x80, 0xbf)) {
      i += 3;
      continue;
    }

    if (p[i] == 0xf0 && i + 3 < n && InRange(p[i + 1], 0x90, 0xbf) &&
        InRange(p[i + 2], 0x80, 0xbf) && InRange(p[i + 3], 0x80, 0xbf)) {
      i += 4;
      continue;
    }

    if (InRange(p[i], 0xf1, 0xf3) && i + 3 < n &&
        InRange(p[i + 1], 0x80, 0xbf) && InRange(p[i + 2], 0x80, 0xbf) &&
        InRange(p[i + 3], 0x80, 0xbf)) {
      i += 4;
      continue;
    }

    if (p[i] == 0xf4 && i + 3 < n && InRange(p[i + 1], 0x80, 0x8f) &&
        InRange(p[i + 2], 0x80, 0xbf) && InRange(p[i + 3], 0x80, 0xbf)) {
      i += 4;
      continue;
    }

    return false;
  }

  return true;
}

bool IsGB2312(const std::string &text) {
  int32_t n = static_cast<int32_t>(text.size());
  int32_t i = 0;
  const uint8_t *p = reinterpret_cast<const uint8_t *>(text.data());
  while (i < n) {
    if (p[i] <= 0x7f) {
      i += 1;
      continue;
    }

    if (InRange(p[i], 0xa1, 0xf7) && i + 1 < n &&
        InRange(p[i + 1], 0xa1, 0xfe)) {
      i += 2;
      continue;
    }

    return false;
  }

  return true;
}

#if defined(_WIN32)
std::string Gb2312ToUtf8(const std::string &text) {
  // https://learn.microsoft.com/en-us/windows/win32/api/stringapiset/nf-stringapiset-multibytetowidechar
  // 936 is from
  // https://learn.microsoft.com/en-us/windows/win32/intl/code-page-identifiers
  // GB2312 -> 936
  int32_t num_wchars =
      MultiByteToWideChar(936, 0, text.c_str(), text.size(), nullptr, 0);
  SHERPA_ONNX_LOGE("num of wchars: %d", num_wchars);
  if (num_wchars == 0) {
    return {};
  }

  std::wstring wstr;
  wstr.resize(num_wchars);
  MultiByteToWideChar(936, 0, text.c_str(), text.size(), wstr.data(),
                      num_wchars);
  // https://learn.microsoft.com/en-us/windows/win32/api/stringapiset/nf-stringapiset-widechartomultibyte
  int32_t num_chars = WideCharToMultiByte(CP_UTF8, 0, wstr.c_str(), -1, nullptr,
                                          0, nullptr, nullptr);
  if (num_chars == 0) {
    return {};
  }

  std::string ans(num_chars, 0);
  WideCharToMultiByte(CP_UTF8, 0, wstr.c_str(), -1, ans.data(), num_chars,
                      nullptr, nullptr);

  return ans;
}
#endif

std::wstring ToWideString(const std::string &s) {
  std::u32string u32 = Utf8ToUtf32(s);
  std::wstring result;
  result.reserve(u32.size());

#if WCHAR_MAX > 0xFFFF
  // wchar_t is 32-bit (Linux, macOS) — direct copy
  for (char32_t cp : u32) {
    result.push_back(static_cast<wchar_t>(cp));
  }
#else
  // wchar_t is 16-bit (Windows) — encode surrogate pairs
  for (char32_t cp : u32) {
    if (cp <= 0xFFFF) {
      result.push_back(static_cast<wchar_t>(cp));
    } else {
      cp -= 0x10000;
      result.push_back(static_cast<wchar_t>(0xD800 + (cp >> 10)));
      result.push_back(static_cast<wchar_t>(0xDC00 + (cp & 0x3FF)));
    }
  }
#endif

  return result;
}

std::string ToString(const std::wstring &s) {
  std::u32string u32;
  u32.reserve(s.size());

#if WCHAR_MAX > 0xFFFF
  // wchar_t is 32-bit — direct copy
  for (wchar_t wc : s) {
    u32.push_back(static_cast<char32_t>(wc));
  }
#else
  // wchar_t is 16-bit — decode surrogate pairs
  for (size_t i = 0; i < s.size(); ++i) {
    auto wc = static_cast<uint16_t>(s[i]);
    if (wc >= 0xD800 && wc <= 0xDBFF) {
      // High surrogate — look for matching low surrogate
      if (i + 1 < s.size()) {
        auto wc2 = static_cast<uint16_t>(s[i + 1]);
        if (wc2 >= 0xDC00 && wc2 <= 0xDFFF) {
          char32_t cp = 0x10000 + ((static_cast<char32_t>(wc - 0xD800) << 10) |
                                   (wc2 - 0xDC00));
          u32.push_back(cp);
          ++i;
          continue;
        }
      }
      // Unpaired high surrogate
      u32.push_back(0xFFFD);
    } else if (wc >= 0xDC00 && wc <= 0xDFFF) {
      // Lone low surrogate
      u32.push_back(0xFFFD);
    } else {
      u32.push_back(static_cast<char32_t>(wc));
    }
  }
#endif

  return Utf32ToUtf8(u32);
}

bool EndsWith(const std::string &haystack, const std::string &needle) {
  if (needle.size() > haystack.size()) {
    return false;
  }

  return std::equal(needle.rbegin(), needle.rend(), haystack.rbegin());
}

bool Contains(const std::string &haystack, const std::string &needle) {
  if (needle.size() > haystack.size()) {
    return false;
  }

  return haystack.find(needle) != std::string::npos;
}

std::vector<std::string> SplitString(const std::string &s, int32_t chunk_size) {
  std::vector<std::string> ans;
  if (chunk_size < 1 || chunk_size > s.size()) {
    ans.push_back(s);
  } else {
    int32_t n = static_cast<int32_t>(s.size());
    int32_t i = 0;
    while (i < n) {
      int32_t end = std::min(i + chunk_size, n);
      ans.push_back(s.substr(i, end - i));
      i = end;
    }
  }
  return ans;
}

std::string Join(const std::vector<std::string> &ss, const std::string &delim) {
  std::ostringstream oss;
  if (!ss.empty()) {
    oss << ss[0];
    for (size_t i = 1; i < ss.size(); ++i) {
      oss << delim << ss[i];
    }
  }
  return oss.str();
}

std::string Utf32ToUtf8(char32_t cp) {
  // Clamp surrogates and out-of-range codepoints to U+FFFD
  if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
    cp = 0xFFFD;
  }

  std::string out;

  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }

  return out;
}

std::u32string Utf8ToUtf32(std::string_view str) {
  std::u32string out;
  out.reserve(str.size());

  const auto *p = reinterpret_cast<const uint8_t *>(str.data());
  const auto *end = p + str.size();

  // RFC 3629 / Unicode Table 3-7 validation with U+FFFD replacement
  // for maximal subpart of ill-formed subsequence (Unicode 3.9)
  while (p < end) {
    uint8_t b0 = *p;
    if (b0 <= 0x7F) {
      // ASCII
      out.push_back(static_cast<char32_t>(b0));
      ++p;
    } else if (InRange(b0, 0xC2, 0xDF)) {
      // 2-byte: U+0080..U+07FF (C2..DF starts at C2 to reject overlongs)
      if (p + 1 < end && InRange(p[1], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x1F) << 6) | (p[1] & 0x3F);
        out.push_back(cp);
        p += 2;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (b0 == 0xE0) {
      // 3-byte: U+0800..U+0FFF — second byte must be A0..BF (reject overlongs)
      if (p + 2 < end && InRange(p[1], 0xA0, 0xBF) &&
          InRange(p[2], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x0F) << 12) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        out.push_back(cp);
        p += 3;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (InRange(b0, 0xE1, 0xEC)) {
      // 3-byte: U+1000..U+CFFF
      if (p + 2 < end && InRange(p[1], 0x80, 0xBF) &&
          InRange(p[2], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x0F) << 12) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        out.push_back(cp);
        p += 3;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (b0 == 0xED) {
      // 3-byte: U+D000..U+D7FF — second byte must be 80..9F (reject surrogates)
      if (p + 2 < end && InRange(p[1], 0x80, 0x9F) &&
          InRange(p[2], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x0F) << 12) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        out.push_back(cp);
        p += 3;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (InRange(b0, 0xEE, 0xEF)) {
      // 3-byte: U+E000..U+FFFF
      if (p + 2 < end && InRange(p[1], 0x80, 0xBF) &&
          InRange(p[2], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x0F) << 12) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        out.push_back(cp);
        p += 3;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (b0 == 0xF0) {
      // 4-byte: U+10000..U+3FFFF — second byte must be 90..BF (reject
      // overlongs)
      if (p + 3 < end && InRange(p[1], 0x90, 0xBF) &&
          InRange(p[2], 0x80, 0xBF) && InRange(p[3], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x07) << 18) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 12) |
                      (static_cast<char32_t>(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        out.push_back(cp);
        p += 4;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (InRange(b0, 0xF1, 0xF3)) {
      // 4-byte: U+40000..U+FFFFF
      if (p + 3 < end && InRange(p[1], 0x80, 0xBF) &&
          InRange(p[2], 0x80, 0xBF) && InRange(p[3], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x07) << 18) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 12) |
                      (static_cast<char32_t>(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        out.push_back(cp);
        p += 4;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else if (b0 == 0xF4) {
      // 4-byte: U+100000..U+10FFFF — second byte must be 80..8F (reject >
      // U+10FFFF)
      if (p + 3 < end && InRange(p[1], 0x80, 0x8F) &&
          InRange(p[2], 0x80, 0xBF) && InRange(p[3], 0x80, 0xBF)) {
        char32_t cp = (static_cast<char32_t>(b0 & 0x07) << 18) |
                      (static_cast<char32_t>(p[1] & 0x3F) << 12) |
                      (static_cast<char32_t>(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        out.push_back(cp);
        p += 4;
      } else {
        out.push_back(0xFFFD);
        ++p;
      }
    } else {
      // Invalid lead byte (C0, C1, F5..FF, or bare continuation 80..BF)
      out.push_back(0xFFFD);
      ++p;
    }
  }

  return out;
}

std::u16string Utf8ToUtf16(const std::string &str) {
  std::u16string out;
  out.reserve(str.size());

  // Utf8ToUtf32 never returns surrogates or code points above U+10FFFF
  for (char32_t cp : Utf8ToUtf32(str)) {
    if (cp >= 0x10000) {
      cp -= 0x10000;
      out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
      out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
    } else {
      out.push_back(static_cast<char16_t>(cp));
    }
  }

  return out;
}

std::string Utf32ToUtf8(const std::u32string &str) {
  std::string out;
  out.reserve(str.size() * 2);  // rough estimate

  for (char32_t cp : str) {
    // Clamp surrogates and out-of-range codepoints to U+FFFD
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      cp = 0xFFFD;
    }

    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  return out;
}

std::string Utf16ToUtf8(const std::u16string &str) {
  std::u32string u32;
  u32.reserve(str.size());

  for (size_t i = 0; i < str.size(); ++i) {
    char32_t c = str[i];
    if (c >= 0xD800 && c <= 0xDBFF && i + 1 < str.size() &&
        str[i + 1] >= 0xDC00 && str[i + 1] <= 0xDFFF) {
      c = 0x10000 + ((c - 0xD800) << 10) + (str[i + 1] - 0xDC00);
      ++i;
    }
    // Utf32ToUtf8 turns an unpaired surrogate into U+FFFD
    u32.push_back(c);
  }

  return Utf32ToUtf8(u32);
}

// Helper: Convert ASCII chars in a std::string to uppercase (leaves non-ASCII
// unchanged)
std::string ToUpperAscii(const std::string &str) {
  std::string out = str;
  for (char &c : out) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc >= 'a' && uc <= 'z') {
      c = static_cast<char>(uc - 'a' + 'A');
    }
  }
  return out;
}

// Helper: Convert ASCII chars in a std::string to lowercase (leaves non-ASCII
// unchanged)
std::string ToLowerAscii(const std::string &str) {
  std::string out = str;
  for (char &c : out) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc >= 'A' && uc <= 'Z') {
      c = static_cast<char>(uc - 'A' + 'a');
    }
  }
  return out;
}

// Detect if a codepoint is a CJK character
bool IsCJK(char32_t cp) {
  return (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x2E80 && cp <= 0xA4CF) ||
         (cp >= 0xA840 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
         (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF65 && cp <= 0xFFDC) ||
         (cp >= 0x20000 && cp <= 0x2FFFF);
}

// Detect if a codepoint belongs to the Hangul script.
bool IsHangul(char32_t cp) {
  return (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F) ||
         (cp >= 0xA960 && cp <= 0xA97F) || (cp >= 0xAC00 && cp <= 0xD7A3) ||
         (cp >= 0xD7B0 && cp <= 0xD7FF) || (cp >= 0xFFA0 && cp <= 0xFFDC);
}

bool ContainsCJK(const std::string &text) {
  std::u32string utf32_text = Utf8ToUtf32(text);
  return ContainsCJK(utf32_text);
}

bool ContainsCJK(const std::u32string &text) {
  for (char32_t cp : text) {
    if (IsCJK(cp)) {
      return true;
    }
  }
  return false;
}

// Detect if a codepoint is a punctuation character.
// Covers ASCII punctuation, CJK Symbols and Punctuation, and Fullwidth forms.
static bool IsPunct(char32_t cp) {
  // ASCII punctuation: ! " # $ % & ' ( ) * + , - . / : ; < = > ? @ [ \ ] ^ _ `
  // { | } ~
  if (cp >= 0x21 && cp <= 0x2F) {
    return true;
  }
  if (cp >= 0x3A && cp <= 0x40) {
    return true;
  }
  if (cp >= 0x5B && cp <= 0x60) {
    return true;
  }
  if (cp >= 0x7B && cp <= 0x7E) {
    return true;
  }
  // CJK Symbols and Punctuation: 。，、；：！？ etc.
  if (cp >= 0x3000 && cp <= 0x303F) {
    return true;
  }
  // Fullwidth punctuation variants
  if (cp >= 0xFF01 && cp <= 0xFF0F) {
    return true;
  }
  if (cp >= 0xFF1A && cp <= 0xFF20) {
    return true;
  }
  if (cp >= 0xFF3B && cp <= 0xFF40) {
    return true;
  }
  if (cp >= 0xFF5B && cp <= 0xFF65) {
    return true;
  }
  return false;
}

// Detect if a codepoint belongs to a script that does not use spaces between
// words: Han, Hiragana, Katakana, etc. Unlike IsCJK(), this excludes Hangul
// since Korean writes spaces between words (eojeol).
static bool IsCjkWithoutWordSpace(char32_t cp) {
  return IsCJK(cp) && !IsHangul(cp);
}

std::string RemoveSpaceBetweenCjk(const std::string &text) {
  std::u32string u32 = Utf8ToUtf32(text);
  if (u32.size() < 2) {
    return text;
  }

  std::u32string ans;
  ans.reserve(u32.size());
  ans.push_back(u32[0]);

  for (size_t i = 1; i < u32.size(); ++i) {
    if (u32[i] == U' ' && i + 1 < u32.size() &&
        ((IsCjkWithoutWordSpace(u32[i - 1]) &&
          IsCjkWithoutWordSpace(u32[i + 1])) ||
         IsPunct(u32[i + 1]))) {
      continue;
    }

    ans.push_back(u32[i]);
  }

  return Utf32ToUtf8(ans);
}

std::string RemoveLeadingSpaces(const std::string &text) {
  size_t start = text.find_first_not_of(' ');
  if (start == std::string::npos) {
    return {};
  }
  if (start == 0) {
    return text;
  }
  return text.substr(start);
}

std::string RemoveLeadingPunct(const std::string &text) {
  std::u32string utf32 = Utf8ToUtf32(text);
  if (utf32.empty() || !IsPunct(utf32[0])) {
    return text;
  }
  return Utf32ToUtf8(utf32.substr(1));
}

std::string GetWord(const std::vector<std::string> &words, int32_t start,
                    int32_t end) {
  std::string ans;

  int32_t ws = words.size();

  if (start >= ws || end >= ws || start < 0 || end < 0) {
    return ans;
  }

  for (int32_t i = start; i <= end; ++i) {
    ans += words[i];
  }

  return ans;
}

bool IsAlphaOrPunct(int ch) { return std::isalpha(ch) || std::ispunct(ch); }

bool IsPunct(const std::string &s) {
  static const std::unordered_set<std::string> puncts = {
      ",",  ".",  "!",  "?", ":", "\"", "'", "，",
      "。", "！", "？", "“", "”", "‘",  "’",
  };
  return puncts.count(s);
}

int32_t ToIntOrDefault(const std::string &s, int32_t default_value) {
  if (s.empty()) return default_value;

  std::string str = Trim(s);

  // Remove surrounding quotes if present
  if (str.size() >= 2 && str.front() == '"' && str.back() == '"') {
    str = Trim(str.substr(1, str.size() - 2));
  }

  // std::from_chars rejects a leading '+', while atoi accepted it. A leading
  // '-' needs no special handling. Reject a doubled sign like "+-8".
  if (!str.empty() && str[0] == '+') {
    str.erase(0, 1);
    if (!str.empty() && (str[0] == '+' || str[0] == '-')) {
      return default_value;
    }
  }

  int32_t value = default_value;
  auto [ptr, ec] = std::from_chars(str.data(), str.data() + str.size(), value);

  // Check for conversion errors or trailing characters
  if (ec != std::errc() || ptr != str.data() + str.size()) {
    return default_value;
  }

  return value;
}

float ToFloatOrDefault(const std::string &s, float default_value) {
  if (s.empty()) return default_value;

  std::string str = s;

  // Remove surrounding quotes if present
  if (str.size() >= 2 && str.front() == '"' && str.back() == '"') {
    str = str.substr(1, str.size() - 2);
  }

  char *end = nullptr;
  errno = 0;
  float value = std::strtof(str.c_str(), &end);

  // No conversion or out of range
  if (end == str.c_str() || errno == ERANGE) {
    return default_value;
  }

  // Reject trailing garbage
  if (*end != '\0') {
    return default_value;
  }

  return value;
}

void LengthsToMask(const std::vector<int64_t> &lengths,
                   std::vector<float> *mask_flat,
                   std::vector<int64_t> *mask_shape) {
  if (lengths.empty()) {
    mask_flat->clear();
    mask_shape->assign({0, 1, 0});
    return;
  }

  const int bsz = static_cast<int>(lengths.size());
  const int64_t max_len = *std::max_element(lengths.begin(), lengths.end());
  if (max_len < 0) {
    SHERPA_ONNX_LOGE("LengthsToMask: max_len (%d) < 0",
                     static_cast<int32_t>(max_len));
    SHERPA_ONNX_EXIT(-1);
  }

  mask_shape->assign({static_cast<int64_t>(lengths.size()), 1, max_len});

  size_t total_size = static_cast<size_t>(bsz) * static_cast<size_t>(max_len);
  mask_flat->assign(total_size, 0.0f);
  for (int b = 0; b < bsz; ++b) {
    int64_t len = lengths[b];
    float *batch_mask = mask_flat->data() + b * max_len;
    std::fill_n(batch_mask, len, 1.0f);
  }
}

std::vector<std::string> SplitByBlankLines(const std::string &text) {
  std::vector<std::string> paragraphs;
  std::string cur;

  auto flush = [&]() {
    std::string s = Trim(cur);
    if (!s.empty()) {
      paragraphs.emplace_back(std::move(s));
    }
    cur.clear();
  };

  size_t start = 0;
  const size_t n = text.size();

  while (start <= n) {
    size_t end = text.find('\n', start);
    if (end == std::string::npos) end = n;

    std::string line = text.substr(start, end - start);
    line = Trim(line);
    if (line.empty()) {
      flush();
    } else {
      if (!cur.empty()) cur.push_back(' ');
      cur += line;
    }

    if (end == n) break;
    start = end + 1;
  }
  flush();
  if (paragraphs.empty()) {
    std::string s = Trim(text);
    if (!s.empty()) paragraphs.emplace_back(std::move(s));
  }
  return paragraphs;
}

namespace {

bool IsSentenceBoundary(char32_t c) {
  return c == U'.' || c == U'!' || c == U'?' || c == U'。' || c == U'！' ||
         c == U'？';
}

bool IsChunkBoundary(char32_t c) {
  return IsSentenceBoundary(c) || c == U',' || c == U';' || c == U':' ||
         c == U'，' || c == U'；' || c == U'：';
}

bool IsSpace(char32_t c) {
  return c == U' ' || c == U'\t' || c == U'\n' || c == U'\r' || c == U'\f' ||
         c == U'\v';
}

// Same as Python's str.isspace().
bool IsPythonSpace(char32_t c) {
  if (c == 0x85 || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20)) {
    return true;
  }
  auto category = utf8proc_category(static_cast<utf8proc_int32_t>(c));
  return category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL ||
         category == UTF8PROC_CATEGORY_ZP;
}

// A letter, a number or '_', like \w in a Python regex.
bool IsPythonWordChar(char32_t c) {
  if (c == U'_') return true;
  switch (utf8proc_category(static_cast<utf8proc_int32_t>(c))) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
      return true;
    default:
      return false;
  }
}

// The Supertonic reference does not end a sentence after these, nor after a
// single capital letter and a period. See chunk_text() in
// https://github.com/supertone-inc/supertonic/blob/912c54b4/py/helper.py
const char32_t *const kSupertonicAbbreviations[] = {
    U"Mr.",   U"Mrs.",  U"Ms.",  U"Dr.",  U"Prof.", U"Sr.",  U"Jr.",
    U"Ph.D.", U"etc.",  U"e.g.", U"i.e.", U"vs.",   U"Inc.", U"Ltd.",
    U"Co.",   U"Corp.", U"St.",  U"Ave.", U"Blvd."};

bool EndsWithSupertonicAbbreviation(const std::u32string &s) {
  for (const char32_t *abbreviation : kSupertonicAbbreviations) {
    size_t len = std::char_traits<char32_t>::length(abbreviation);
    if (s.size() >= len &&
        s.compare(s.size() - len, len, abbreviation, len) == 0) {
      return true;
    }
  }

  size_t n = s.size();
  return n >= 2 && s[n - 1] == U'.' && s[n - 2] >= U'A' && s[n - 2] <= U'Z' &&
         (n == 2 || !IsPythonWordChar(s[n - 3]));
}

// Return true if the last character of s, a chunk boundary, is part of a
// number, an abbreviation or a domain name, e.g., "3.14", "10:30", "1,000",
// "U.S.", "Dr. Smith" or "example.com". next is the character after s, or 0.
bool EndsInsideNumberOrAbbreviation(const std::u32string &s, char32_t next) {
  char32_t c = s.back();
  char32_t prev = s.size() > 1 ? s[s.size() - 2] : 0;
  auto is_digit = [](char32_t d) { return d >= U'0' && d <= U'9'; };

  if (c == U'.' || c == U',' || c == U':') {
    if (is_digit(prev) && is_digit(next)) return true;
  }

  // A capital letter after the period is more likely a missing space, e.g.,
  // "It works.Try it".
  return c == U'.' &&
         (EndsWithSupertonicAbbreviation(s) ||
          (IsPythonWordChar(prev) && next >= U'a' && next <= U'z'));
}

struct SupertonicSentence {
  std::string text;
  // Whether whitespace followed the sentence in the text.
  bool space_after = false;
};

// Like the reference's chunk_text(): '.', '!' and '?' end a sentence only
// when whitespace follows them, and not after the abbreviations above. So
// "3.14", "www.example.com", "U.S." and the period in '"Hi." she said' do not
// end one. The reference does not split at '。', '！' and '？'. They still end
// a sentence here, so that CJK text longer than max_len is cut at a sentence
// end, and space_after says not to add a space when joining the sentences.
// '।' (Hindi), '۔' (Urdu) and '؟' (Arabic, Urdu) are treated like '.'.
std::vector<SupertonicSentence> SplitSentencesLikeSupertonic(
    const std::string &text) {
  std::vector<SupertonicSentence> sentences;
  std::u32string cur;
  auto flush = [&](bool space_after) {
    std::string s = Trim(Utf32ToUtf8(cur));
    if (!s.empty()) sentences.push_back({std::move(s), space_after});
    cur.clear();
  };

  std::u32string u32 = Utf8ToUtf32(text);
  for (size_t i = 0; i < u32.size(); ++i) {
    char32_t c = u32[i];
    cur.push_back(c);
    bool space_follows = i + 1 < u32.size() && IsPythonSpace(u32[i + 1]);
    bool ends_sentence =
        c == U'。' || c == U'！' || c == U'？' ||
        ((c == U'.' || c == U'!' || c == U'?' || c == U'।' || c == U'۔' ||
          c == U'؟') &&
         space_follows &&
         !EndsWithSupertonicAbbreviation(cur));
    if (ends_sentence) {
      flush(space_follows);
      while (i + 1 < u32.size() && IsPythonSpace(u32[i + 1])) {
        ++i;
      }
    }
  }
  flush(false);
  return sentences;
}

size_t CountCodepoints(const std::string &s) { return Utf8ToUtf32(s).size(); }

bool NeedSpaceBetween(const std::string &left, const std::string &right) {
  if (left.empty() || right.empty()) {
    return false;
  }

  auto left_u32 = Utf8ToUtf32(left);
  auto right_u32 = Utf8ToUtf32(right);
  if (left_u32.empty() || right_u32.empty()) {
    return false;
  }

  char32_t last = left_u32.back();
  char32_t first = right_u32.front();

  if (IsSpace(last) || IsSpace(first)) {
    return false;
  }

  // Add space between punctuation and a following letter (e.g., "world")
  if (IsChunkBoundary(last) && !IsChunkBoundary(first) && !IsSpace(first)) {
    return true;
  }

  if (IsCJK(last) || IsCJK(first)) {
    return false;
  }

  return true;
}

}  // namespace

std::vector<std::string> SplitByPunctuation(const std::string &text) {
  std::vector<std::string> sentences;
  std::u32string cur;
  auto flush = [&]() {
    std::string s = Trim(Utf32ToUtf8(cur));
    if (!s.empty()) sentences.emplace_back(std::move(s));
    cur.clear();
  };
  for (char32_t c : Utf8ToUtf32(text)) {
    cur.push_back(c);
    if (IsSentenceBoundary(c)) {
      flush();
    }
  }
  flush();
  return sentences;
}

std::vector<std::string> SplitByAllPunctuation(const std::string &text) {
  std::vector<std::string> sentences;
  std::u32string cur;
  auto flush = [&]() {
    std::string s = Trim(Utf32ToUtf8(cur));
    if (!s.empty()) sentences.emplace_back(std::move(s));
    cur.clear();
  };
  std::u32string u32 = Utf8ToUtf32(text);
  for (size_t i = 0; i < u32.size(); ++i) {
    cur.push_back(u32[i]);
    char32_t next = i + 1 < u32.size() ? u32[i + 1] : 0;
    if (IsChunkBoundary(u32[i]) && !EndsInsideNumberOrAbbreviation(cur, next)) {
      flush();
    }
  }
  flush();
  return sentences;
}

std::vector<std::string> MergeShortSentences(
    const std::vector<std::string> &sentences, size_t min_chars) {
  std::vector<std::string> merged;
  std::string buffer;

  for (const auto &s : sentences) {
    std::string piece = Trim(s);
    if (piece.empty()) {
      continue;
    }

    if (!buffer.empty() && NeedSpaceBetween(buffer, piece)) {
      buffer += ' ';
    }
    buffer += piece;

    if (CountCodepoints(buffer) >= min_chars) {
      merged.push_back(Trim(buffer));
      buffer.clear();
    }
  }

  if (!buffer.empty()) {
    merged.push_back(Trim(buffer));
  }

  return merged;
}

std::vector<std::string> SplitLongSentence(const std::string &sentence,
                                           size_t max_chars) {
  std::vector<std::string> chunks;
  if (max_chars == 0) return chunks;
  std::string s = Trim(sentence);
  if (s.empty()) return chunks;

  std::u32string u32 = Utf8ToUtf32(s);
  size_t start = 0;
  const size_t len = u32.size();
  while (start < len) {
    size_t end = std::min(start + max_chars, len);
    if (end >= len) {
      std::string piece = Trim(Utf32ToUtf8(u32.substr(start)));
      if (!piece.empty()) {
        chunks.emplace_back(std::move(piece));
      }
      break;
    }

    size_t split_pos = end;
    bool found = false;
    for (size_t i = end; i > start; --i) {
      char32_t c = u32[i - 1];
      if (IsSpace(c)) {
        split_pos = i - 1;
        found = true;
        break;
      }

      if (IsChunkBoundary(c)) {
        split_pos = i;
        found = true;
        break;
      }
    }

    if (!found || split_pos <= start) {
      split_pos = end;
    }

    std::string piece = Trim(Utf32ToUtf8(u32.substr(start, split_pos - start)));
    if (!piece.empty()) {
      chunks.emplace_back(std::move(piece));
    }

    start = split_pos;
    while (start < len && IsSpace(u32[start])) {
      ++start;
    }
  }
  return chunks;
}

std::vector<std::string> ChunkText(const std::string &text, size_t max_len) {
  std::vector<std::string> chunks;
  if (max_len == 0) return chunks;

  std::string text_single = Trim(text);
  if (text_single.empty()) return chunks;

  std::string cur;

  auto flush = [&]() {
    std::string s = Trim(cur);
    if (!s.empty()) chunks.emplace_back(std::move(s));
    cur.clear();
  };

  auto paragraphs = SplitByBlankLines(text_single);
  for (const auto &para : paragraphs) {
    auto sentences = SplitSentencesLikeSupertonic(para);
    bool space_before = false;
    for (const auto &sent : sentences) {
      auto pieces = SplitLongSentence(sent.text, max_len);
      bool first_piece = true;
      for (auto &p : pieces) {
        if (p.empty()) continue;

        // Between two sentences, add a space only where the text has one.
        bool need_space = first_piece ? space_before : NeedSpaceBetween(cur, p);
        first_piece = false;

        if (cur.empty()) {
          cur = std::move(p);
          continue;
        }

        size_t projected_len =
            CountCodepoints(cur) + CountCodepoints(p) + (need_space ? 1 : 0);
        if (projected_len <= max_len) {
          if (need_space) {
            cur.push_back(' ');
          }
          cur += p;
        } else {
          flush();
          cur = std::move(p);
        }
      }
      space_before = sent.space_after;
    }
    // Like the reference, a chunk does not go past the end of a paragraph.
    flush();
  }

  if (chunks.empty()) chunks.emplace_back(std::move(text_single));
  return chunks;
}

std::string PreparePocketTtsText(const std::string &text) {
  // IsPythonSpace(), so that U+00A0 and the like are stripped like the
  // reference's text.strip() does.
  std::u32string u32 = Utf8ToUtf32(text);
  size_t begin = 0;
  size_t end = u32.size();
  while (begin < end && IsPythonSpace(u32[begin])) {
    ++begin;
  }
  while (end > begin && IsPythonSpace(u32[end - 1])) {
    --end;
  }
  u32 = u32.substr(begin, end - begin);
  if (u32.empty()) return {};

  auto category = utf8proc_category(static_cast<utf8proc_int32_t>(u32.back()));
  switch (category) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
      u32.push_back(U'.');
      break;
    default:
      break;
  }

  u32[0] = static_cast<char32_t>(
      utf8proc_toupper(static_cast<utf8proc_int32_t>(u32[0])));

  return Utf32ToUtf8(u32);
}

int32_t CountWords(const std::string &text) {
  std::u32string u32 = Utf8ToUtf32(text);
  int32_t count = 0;
  bool in_word = false;

  for (char32_t c : u32) {
    if (IsCJK(c) || IsSentenceBoundary(c)) {
      // Each CJK character or sentence-ending punctuation is a word
      count++;
      in_word = false;
    } else if (IsSpace(c) || c == U',' || c == U';' || c == U':' ||
               c == U'，' || c == U'；' || c == U'：') {
      // Word boundary
      in_word = false;
    } else {
      if (!in_word) {
        count++;
        in_word = true;
      }
    }
  }

  return count;
}

std::vector<std::string> MergeShortSentencesByWords(
    const std::vector<std::string> &sentences, size_t min_words) {
  std::vector<std::string> merged;
  std::string buffer;

  for (const auto &s : sentences) {
    std::string piece = Trim(s);
    if (piece.empty()) continue;

    // SplitByAllPunctuation strips the space after the punctuation. Add it
    // back, e.g., "Well, yes", but not before CJK text or more punctuation.
    if (!buffer.empty() &&
        IsChunkBoundary(static_cast<unsigned char>(buffer.back()))) {
      char32_t first = Utf8ToUtf32(piece).front();
      if (!IsCJK(first) && !IsChunkBoundary(first)) {
        buffer += ' ';
      }
    }
    buffer += piece;

    if (static_cast<size_t>(CountWords(buffer)) >= min_words) {
      merged.push_back(Trim(buffer));
      buffer.clear();
    }
  }

  if (!buffer.empty()) {
    merged.push_back(Trim(buffer));
  }

  return merged;
}

std::vector<std::string> SplitLongSentenceByWords(const std::string &sentence,
                                                  size_t max_words) {
  std::vector<std::string> chunks;
  if (max_words == 0) return chunks;
  std::string s = Trim(sentence);
  if (s.empty()) return chunks;

  std::u32string u32 = Utf8ToUtf32(s);
  size_t start = 0;
  const size_t len = u32.size();

  while (start < len) {
    // Count words from start
    int32_t word_count = 0;
    bool in_word = false;
    size_t end = start;

    for (size_t i = start; i < len; ++i) {
      char32_t c = u32[i];
      if (IsCJK(c) || IsSentenceBoundary(c)) {
        word_count++;
        in_word = false;
      } else if (IsSpace(c) || c == U',' || c == U';' || c == U':' ||
                 c == U'，' || c == U'；' || c == U'：') {
        in_word = false;
      } else {
        if (!in_word) {
          word_count++;
          in_word = true;
        }
      }

      if (static_cast<size_t>(word_count) > max_words) {
        break;
      }
      end = i + 1;
    }

    if (end >= len) {
      std::string piece = Trim(Utf32ToUtf8(u32.substr(start)));
      if (!piece.empty()) chunks.emplace_back(std::move(piece));
      break;
    }

    // Try to split at punctuation or space boundary
    size_t split_pos = end;
    bool found = false;
    for (size_t i = end; i > start; --i) {
      char32_t c = u32[i - 1];
      if (IsSpace(c)) {
        split_pos = i - 1;
        found = true;
        break;
      }
      if (IsChunkBoundary(c)) {
        split_pos = i;
        found = true;
        break;
      }
    }

    if (!found || split_pos <= start) {
      // Force split at end. The `split_pos <= start` case happens when the
      // only boundary found is the separator we started on; splitting there
      // would not advance `start` and the loop below would never terminate.
      split_pos = end;
    }

    std::string piece = Trim(Utf32ToUtf8(u32.substr(start, split_pos - start)));
    if (!piece.empty()) chunks.emplace_back(std::move(piece));

    start = split_pos;
    while (start < len && IsSpace(u32[start])) {
      ++start;
    }
  }

  return chunks;
}

std::vector<LexiconEntry> ParseLexiconFile(std::istream &is,
                                           int32_t *max_phrase_len_out) {
  std::vector<LexiconEntry> entries;
  int32_t max_phrase_len = 0;

  std::string line;
  while (std::getline(is, line)) {
    if (line.empty() || line[0] == '#') continue;

    std::string key;
    std::vector<std::string> phonemes;

    auto pos = line.find("||");
    if (pos != std::string::npos) {
      // New-format: word || phone1 phone2 ...
      key = NormalizeLexiconKey(Trim(line.substr(0, pos)));
      std::istringstream pss(Trim(line.substr(pos + 2)));
      std::string phone;
      while (pss >> phone) {
        phonemes.push_back(std::move(phone));
      }
    } else {
      // Old-format: word phone1 phone2 ...
      std::istringstream iss(line);
      std::string word;
      iss >> word;
      if (word.empty()) continue;
      key = NormalizeLexiconKey(word);
      std::string phone;
      while (iss >> phone) {
        phonemes.push_back(std::move(phone));
      }
    }

    if (key.empty() || phonemes.empty()) continue;

    // Count lookup tokens: CJK one per character, and one each for a space,
    // a punctuation mark or a plain word run. That matches how the
    // space-preserving frontends tokenize, and it is an upper bound on the
    // longest-match loop's `len`, which every caller clamps with `n - i`, so
    // over-estimating is safe and under-estimating silently skips multi-token
    // entries (e.g. a two-character `中国` key).
    int32_t word_count = CountLexiconPhraseWords(key);
    if (word_count > max_phrase_len) {
      max_phrase_len = word_count;
    }

    // Split multi-codepoint phonemes into individual characters,
    // but only if the last codepoint is NOT a digit (0-9) or letter (a-z).
    // Pinyin tokens like "ao3", "zhong1", "de" end with digit/letter → keep.
    // IPA phonemes like "dˈ", "oʊ", "ɑː" end with non-alphanumeric → split.
    std::vector<std::string> split_phonemes;
    for (const auto &p : phonemes) {
      std::u32string u32 = Utf8ToUtf32(p);
      bool keep = u32.size() <= 1;
      if (!keep) {
        char32_t last = u32.back();
        keep = (last >= U'0' && last <= U'9') ||
               (last >= U'a' && last <= U'z') || (last >= U'A' && last <= U'Z');
      }
      if (keep) {
        split_phonemes.push_back(p);
      } else {
        for (char32_t cp : u32) {
          split_phonemes.push_back(Utf32ToUtf8(std::u32string(1, cp)));
        }
      }
    }

    entries.push_back({std::move(key), std::move(split_phonemes)});
  }

  if (max_phrase_len_out) {
    *max_phrase_len_out = max_phrase_len;
  }

  return entries;
}

}  // namespace sherpa_onnx
