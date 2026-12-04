// sherpa-onnx/csrc/offline-tts-impl.h
//
// Copyright (c)  2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_OFFLINE_TTS_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TTS_IMPL_H_

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/offline-tts.h"

namespace sherpa_onnx {

class OfflineTtsImpl {
 public:
  virtual ~OfflineTtsImpl() = default;

  static std::unique_ptr<OfflineTtsImpl> Create(const OfflineTtsConfig &config);

  template <typename Manager>
  static std::unique_ptr<OfflineTtsImpl> Create(Manager *mgr,
                                                const OfflineTtsConfig &config);

  [[deprecated("Use Generate(text, GenerationConfig, callback) instead")]]
  virtual GeneratedAudio Generate(
      const std::string &text, int64_t sid = 0, float speed = 1.0,
      GeneratedAudioCallback callback = nullptr) const {
    SHERPA_ONNX_LOGE("Not implemented yet. Only some models support this");
    SHERPA_ONNX_LOGE("Please use sherpa-onnx > v1.12.30");
    return {};
  }

  virtual GeneratedAudio Generate(
      const std::string &text, const GenerationConfig &config,
      GeneratedAudioCallback callback = nullptr) const {
    SHERPA_ONNX_LOGE("Not implemented yet. Only some models support this");
    return {};
  }

  virtual GeneratedAudio Generate(
      const std::string &text, const std::string &prompt_text,
      const std::vector<float> &prompt_samples, int32_t sample_rate,
      float speed = 1.0, int32_t num_step = 4,
      GeneratedAudioCallback callback = nullptr) const {
    SHERPA_ONNX_LOGE("Not implemented yet. Only some models support this");
    return {};
  }

  // Return the sample rate of the generated audio
  virtual int32_t SampleRate() const = 0;

  // Number of supported speakers.
  // If it supports only a single speaker, then it return 0 or 1.
  virtual int32_t NumSpeakers() const { return 1; }

  // Language/voice of the model, e.g., "en-us". Empty if not available.
  virtual std::string Lang() const { return ""; }

  // Return false if the engine cannot convert the words of plain text to
  // tokens, e.g., because no lexicon is available. Generate() then drops the
  // words and returns empty audio or audio of only the characters that are
  // tokens themselves, unless the engine accepts the input as tokens or
  // phoneme codepoints in GenerationConfig. See OfflineTts::HasTextFrontend().
  virtual bool HasTextFrontend() const { return true; }

  std::vector<int64_t> AddBlank(const std::vector<int64_t> &x,
                                int32_t blank_id = 0) const;

 protected:
  // The model metadata `voice` may contain several space-separated languages,
  // e.g. "zh en-us" for a bilingual model. The phonemizer needs a single voice,
  // so return only the last one (e.g. "en-us").
  static std::string LastLang(const std::string &voice) {
    auto pos = voice.rfind(' ');
    return (pos == std::string::npos) ? voice : voice.substr(pos + 1);
  }
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TTS_IMPL_H_
