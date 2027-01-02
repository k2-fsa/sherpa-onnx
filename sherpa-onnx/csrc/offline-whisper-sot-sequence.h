// sherpa-onnx/csrc/offline-whisper-sot-sequence.h
//
// Copyright (c)  2027  Yash Nimde

#ifndef SHERPA_ONNX_CSRC_OFFLINE_WHISPER_SOT_SEQUENCE_H_
#define SHERPA_ONNX_CSRC_OFFLINE_WHISPER_SOT_SEQUENCE_H_

#include <cstdint>
#include <vector>

namespace sherpa_onnx {

// The decoder writes the language at index 1 and the task at index 2 of a
// multilingual sot_sequence, so such a model needs at least [sot, lang, task].
inline bool IsValidWhisperSotSequence(const std::vector<int64_t> &sot_sequence,
                                      bool is_multilingual) {
  return sot_sequence.size() >= (is_multilingual ? 3u : 1u);
}

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_WHISPER_SOT_SEQUENCE_H_
