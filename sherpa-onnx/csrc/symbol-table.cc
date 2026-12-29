// sherpa-onnx/csrc/symbol-table.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/symbol-table.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "sherpa-onnx/csrc/macros.h"

#if __ANDROID_API__ >= 9
#include "android/asset_manager.h"
#include "android/asset_manager_jni.h"
#endif

#if __OHOS__
#include "rawfile/raw_file_manager.h"
#endif

#include "sherpa-onnx/csrc/base64-decode.h"
#include "sherpa-onnx/csrc/bbpe.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/lexicon.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

namespace {
// copied from
// https://stackoverflow.com/questions/216823/how-to-trim-a-stdstring
const char *ws = " \t\n\r\f\v";

// trim from end of string (right)
inline void TrimRight(std::string *s, const char *t = ws) {
  s->erase(s->find_last_not_of(t) + 1);
}

// trim from beginning of string (left)
inline void TrimLeft(std::string *s, const char *t = ws) {
  s->erase(0, s->find_first_not_of(t));
}

// trim from both ends of string (right then left)
inline void Trim(std::string *s, const char *t = ws) {
  TrimRight(s, t);
  TrimLeft(s, t);
}

bool IsByteBPE(const char *s, int32_t n) {
  const uint8_t *p = reinterpret_cast<const uint8_t *>(s);
  if (n >= 3 && p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81) {
    return IsByteBPE(s + 3, n - 3);
  }

  for (int32_t i = 0; i != n; ++i) {
    if (p[i] > 0xc6) {
      return false;
    }
  }

  return true;
}

bool IsByteBPE(const std::unordered_map<std::string, int32_t> &sym2id) {
  uint8_t max_v = 0;
  for (const auto &p : sym2id) {
    const auto &s = p.first;
    if (!IsByteBPE(s.c_str(), s.size())) {
      return false;
    }

    uint8_t m = 0;
    if (s.size() >= 3) {
      const uint8_t *p = reinterpret_cast<const uint8_t *>(s.c_str());

      if (p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81) {
        if (s.size() > 3) {
          m = *std::max_element(
              reinterpret_cast<const uint8_t *>(s.data()) + 3,
              reinterpret_cast<const uint8_t *>(s.data()) + s.size());
        } else {
          m = 0;
        }
      } else {
        m = *std::max_element(
            reinterpret_cast<const uint8_t *>(s.data()),
            reinterpret_cast<const uint8_t *>(s.data()) + s.size());
      }
    } else {
      m = *std::max_element(
          reinterpret_cast<const uint8_t *>(s.data()),
          reinterpret_cast<const uint8_t *>(s.data()) + s.size());
    }

    max_v = (m > max_v) ? m : max_v;
  }

  return static_cast<uint8_t>(max_v) == 0xc6;
}

}  // namespace

std::unordered_map<std::string, int32_t> ReadTokens(
    std::istream &is,
    std::unordered_map<int32_t, std::string> *id2token /*= nullptr*/) {
  std::unordered_map<std::string, int32_t> token2id;

  std::string line;

  std::string sym;
  int32_t id = -1;
  while (std::getline(is, line)) {
    Trim(&line);
    std::istringstream iss(line);
    iss >> sym;
    if (iss.eof()) {
      id = ToIntOrDefault(sym, -1);
      if (id == -1) {
        SHERPA_ONNX_LOGE("Error: %s", line.c_str());
        continue;
      }
      sym = " ";
    } else {
      iss >> id;
    }

    // eat the trailing \r\n on windows
    iss >> std::ws;
    if (!iss.eof()) {
      SHERPA_ONNX_LOGE("Error: %s", line.c_str());
      SHERPA_ONNX_EXIT(-1);
    }

#if 0
    if (token2id.count(sym)) {
      SHERPA_ONNX_LOGE("Duplicated token %s. Line %s. Existing ID: %d",
                       sym.c_str(), line.c_str(), token2id.at(sym));
      SHERPA_ONNX_EXIT(-1);
    }
#endif
    if (id2token) {
      id2token->insert({id, sym});
    }

    token2id.insert({std::move(sym), id});
  }

  return token2id;
}

SymbolTable::SymbolTable(const std::string &filename, bool is_file) {
  if (is_file) {
    auto is = OpenInputFile(filename);
    Init(is);
  } else {
    std::istringstream iss(filename);
    Init(iss);
  }
}

template <typename Manager>
SymbolTable::SymbolTable(Manager *mgr, const std::string &filename) {
  auto buf = ReadFile(mgr, filename);

  std::istringstream is(std::string(buf.data(), buf.size()));
  Init(is);
}

static bool IsBpeVocab(const std::unordered_map<std::string, int32_t> &sym2id) {
  // Single characters may have any ID. Sentencepiece adds them after the merges
  auto is_available = [&sym2id](const std::u32string &s, int32_t id) {
    if (s.size() == 1) {
      return true;
    }

    auto it = sym2id.find(Utf32ToUtf8(s));
    return it != sym2id.end() && it->second < id;
  };

  bool has_merges = false;
  for (const auto &p : sym2id) {
    std::u32string s = Utf8ToUtf32(p.first);
    // Two characters are always a merge, also in unigram models.
    // Skip also special tokens, e.g., <unk>, <blk>, <|de|>
    if (s.size() < 3 || (s.front() == '<' && s.back() == '>')) {
      continue;
    }

    bool found = false;
    for (size_t i = 1; i < s.size() && !found; ++i) {
      found = is_available(s.substr(0, i), p.second) &&
              is_available(s.substr(i), p.second);
    }

    if (!found) {
      return false;
    }

    has_merges = true;
  }

  return has_merges;
}

void SymbolTable::Init(std::istream &is) {
  sym2id_ = ReadTokens(is, &id2sym_);
  is_bbpe_ = IsByteBPE(sym2id_);
  is_bpe_ = !is_bbpe_ && IsBpeVocab(sym2id_);

  if (sym2id_.count("<0x00>") && sym2id_.count("<0xFF>") &&
      ((sym2id_.at("<0xFF>") - sym2id_.at("<0x00>")) == 255)) {
    is_bpe_with_byte_fallback_ = true;
    id_for_0x00_ = sym2id_.at("<0x00>");
  }
}

std::string SymbolTable::ToString() const {
  std::ostringstream os;
  char sep = ' ';
  for (const auto &p : sym2id_) {
    os << p.first << sep << p.second << "\n";
  }
  return os.str();
}

const std::string SymbolTable::operator[](int32_t id) const {
  std::string sym = id2sym_.at(id);
  if (sym.size() >= 3 && !is_bbpe_) {
    // For BPE-based models, we replace ▁ with a space
    // Unicode 9601, hex 0x2581, utf8 0xe29681
    const uint8_t *p = reinterpret_cast<const uint8_t *>(sym.c_str());
    if (p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81) {
      sym = sym.replace(0, 3, " ");
    }
  }

  // for BPE with byte_fallback
  // id 0 is blank, id 1 is sos/eos, id 2 is unk
  //
  // Note: For moonshine models, 0 is <unk>, 1, is <s>, 2 is</s>
  if (is_bpe_with_byte_fallback_ && sym.size() == 6 && sym[0] == '<' &&
      sym[1] == '0' && sym[2] == 'x' && sym[5] == '>') {
    std::ostringstream os;
    os << std::hex << std::uppercase << (id - id_for_0x00_);

    if (std::string(sym.data() + 3, sym.data() + 5) == os.str()) {
      uint8_t i = id - id_for_0x00_;
      sym = std::string(&i, &i + 1);
    }
  }
  return sym;
}

int32_t SymbolTable::operator[](const std::string &sym) const {
  return sym2id_.at(sym);
}

bool SymbolTable::Contains(int32_t id) const { return id2sym_.count(id) != 0; }

bool SymbolTable::Contains(const std::string &sym) const {
  return sym2id_.count(sym) != 0;
}

std::ostream &operator<<(std::ostream &os, const SymbolTable &symbol_table) {
  return os << symbol_table.ToString();
}

void SymbolTable::ApplyBase64Decode() {
  sym2id_.clear();
  for (auto &p : id2sym_) {
    if (p.second == " ") {
      // for FunASR nano models, there is an empty string in the tokens.txt,
      // which is converted to " " while reading it in sherpa-onnx. We convert
      // it back to "" here
      p.second = "";
    } else {
      p.second = Base64Decode(p.second);
    }
    sym2id_[p.second] = p.first;
  }
}

// Whether a word boundary after the text decoded so far becomes a space.
// Not after a space or a control byte, and not after a CJK character: bbpe
// models are trained on text in which each CJK character is a word of its own
// (icefall's tokenize_by_CJK_char), so those boundaries are not real spaces.
// After any other character, including non-ASCII letters such as ŋ or é, it
// does.
static bool NeedsSpaceBeforeNextWord(const std::string &decoded) {
  if (decoded.empty()) {
    return false;
  }

  // Start of the last UTF-8 character
  size_t i = decoded.size() - 1;
  while (i > 0 && (static_cast<uint8_t>(decoded[i]) & 0xc0) == 0x80) {
    --i;
  }

  auto lead = static_cast<uint8_t>(decoded[i]);
  if (lead < 0x80) {
    return lead != ' ' && std::isprint(lead);
  }

  std::u32string last = Utf8ToUtf32(std::string_view(decoded).substr(i));
  // An incomplete or invalid character gets no space, as before.
  return last.size() == 1 && last[0] != 0xFFFD && !IsCJK(last[0]);
}

std::string SymbolTable::DecodeByteBpe(const std::string &text) const {
  if (!is_bbpe_) {
    return text;
  }

  const auto &bbpe_table = GetByteBpeTable();
  std::string ans;

  // Look up one code point at a time. SplitUtf8() merges letters into words,
  // and some of the letters byte-level BPE uses as byte symbols (e.g., ŋ, Ɛ)
  // are letters it keeps inside words.
  for (char32_t cp : Utf8ToUtf32(text)) {
    if (cp < 0x80 && std::isspace(static_cast<int>(cp))) {
      continue;
    }

    std::string s = Utf32ToUtf8(cp);
    if (s == "▁") {
      if (NeedsSpaceBeforeNextWord(ans)) {
        ans.push_back(' ');
      }
    } else if (bbpe_table.count(s)) {
      ans.push_back(bbpe_table.at(s));
    } else if (std::isprint(static_cast<uint8_t>(s[0]))) {
      ans.append(s);
    } else {
      // Should not happen
      SHERPA_ONNX_LOGE("Skip OOV: %s from %s", s.c_str(), text.c_str());
    }
  }

  // TODO(fangjun): Filter invalid utf-8 sequences
  return ans;
}

#if __ANDROID_API__ >= 9
template SymbolTable::SymbolTable(AAssetManager *mgr,
                                  const std::string &filename);
#endif

#if __OHOS__
template SymbolTable::SymbolTable(NativeResourceManager *mgr,
                                  const std::string &filename);
#endif

}  // namespace sherpa_onnx
