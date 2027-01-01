// sherpa-onnx/csrc/offline-text-chunk.cc
//
// Copyright (c)  2026  Xiaomi Corporation

#include "sherpa-onnx/csrc/offline-text-chunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {
namespace {

// Move a byte offset back to a UTF-8 character boundary, without splitting
// or copying the whole document. SplitUtf8() instead returns whitespace words.
size_t Utf8Boundary(const std::string &text, size_t end) {
  while (end > 0 && end < text.size() &&
         (static_cast<uint8_t>(text[end]) & 0xc0) == 0x80) {
    --end;
  }

  return end;
}

// Return the end of the last boundary in text[begin, end) that is not part of
// a number, an abbreviation or a domain name, e.g., "3.14", "Dr. Smith" or
// "example.com". Return 0 if there is none.
size_t FindLastBoundaryEnd(const std::string &text, size_t begin, size_t end,
                           std::string_view boundary) {
  const std::string_view candidate(text.data() + begin, end - begin);

  size_t pos = candidate.rfind(boundary);
  while (pos != std::string_view::npos) {
    const size_t boundary_end = pos + boundary.size();
    const char next =
        begin + boundary_end < text.size() ? text[begin + boundary_end] : 0;

    if (!EndsInsideNumberOrAbbreviation(
            Utf8ToUtf32(candidate.substr(0, boundary_end)),
            static_cast<uint8_t>(next))) {
      return begin + boundary_end;
    }

    if (pos == 0) {
      break;
    }
    pos = candidate.rfind(boundary, pos - 1);
  }

  return 0;
}

}  // namespace

OfflineTextChunk FindNextOfflineTextChunk(
    const std::string &text, size_t begin, size_t max_candidate_bytes,
    const std::function<bool(std::string_view)> &fits) {
  OfflineTextChunk chunk;
  chunk.begin = begin;
  chunk.end = begin;

  if (begin >= text.size() || max_candidate_bytes == 0) {
    return chunk;
  }

  size_t end = begin + std::min(text.size() - begin, max_candidate_bytes);
  end = Utf8Boundary(text, end);
  const std::string_view source(text);

  while (end > begin && !fits(source.substr(begin, end - begin))) {
    size_t next = Utf8Boundary(text, begin + (end - begin) / 2);
    if (next == begin) {
      // The first code point may occupy four bytes. Try it before giving up.
      next = begin + 1;
      while (next < text.size() &&
             (static_cast<uint8_t>(text[next]) & 0xc0) == 0x80) {
        ++next;
      }

      if (next >= end || !fits(source.substr(begin, next - begin))) {
        return chunk;
      }
    }

    end = next;
  }

  if (end == begin) {
    return chunk;
  }

  // Keep the whole candidate when it reaches the end. Otherwise first prefer
  // a sentence-ending punctuation boundary anywhere in the candidate. This
  // keeps complete sentences together even when the punctuation is before the
  // candidate's latter half.
  if (end < text.size()) {
    // The danda and the Urdu full stop come before ".", since "." is mostly
    // used for abbreviations and decimals in such text.
    const char *punctuation_boundaries[] = {"\n", "।", "۔", ".", "!",
                                            "?",  "。", "！", "？", "؟"};
    bool selected_punctuation = false;
    for (const auto *boundary : punctuation_boundaries) {
      size_t preferred = FindLastBoundaryEnd(text, begin, end, boundary);
      if (preferred != 0 && fits(source.substr(begin, preferred - begin))) {
        end = preferred;
        selected_punctuation = true;
        break;
      }
    }

    if (selected_punctuation) {
      chunk.end = end;
      chunk.paragraph_end = text[end - 1] == '\n';
      return chunk;
    }

    // If no sentence-ending punctuation fits, prefer a boundary in the
    // latter half so whitespace cannot cause tiny chunks.
    const size_t lower = begin + (end - begin) / 2;
    const std::string_view suffix(text.data() + lower, end - lower);
    const char *other_boundaries[] = {" ", "\t", ";", ","};
    for (const auto *boundary : other_boundaries) {
      size_t relative_pos = suffix.rfind(boundary);
      if (relative_pos == std::string_view::npos) {
        continue;
      }

      size_t pos = lower + relative_pos;
      size_t preferred = pos + std::char_traits<char>::length(boundary);
      if (preferred <= end && fits(source.substr(begin, preferred - begin))) {
        end = preferred;
        break;
      }
    }
  }

  chunk.end = end;
  chunk.paragraph_end = text[end - 1] == '\n';
  return chunk;
}

}  // namespace sherpa_onnx
