// sherpa-onnx/csrc/offline-tts.h
//
// Copyright (c)  2023  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_TTS_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TTS_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "sherpa-onnx/csrc/offline-tts-model-config.h"
#include "sherpa-onnx/csrc/parse-options.h"

namespace sherpa_onnx {

struct OfflineTtsConfig {
  OfflineTtsModelConfig model;
  // If not empty, it contains a list of rule FST filenames.
  // Filenames are separated by a comma.
  // Example value: rule1.fst,rule2,fst,rule3.fst
  //
  // If there are multiple rules, they are applied from left to right.
  std::string rule_fsts;

  // If there are multiple FST archives, they are applied from left to right.
  std::string rule_fars;

  // Maximum number of sentences that we process at a time.
  // This is to avoid OOM for very long input text.
  // If you set it to -1, then we process all sentences in a single batch.
  int32_t max_num_sentences = 1;

  // A silence interval contains audio samples with value close to 0.
  //
  // the duration of the new interval is old_duration * silence_scale.
  float silence_scale = 0.2;

  OfflineTtsConfig() = default;
  OfflineTtsConfig(const OfflineTtsModelConfig &model,
                   const std::string &rule_fsts, const std::string &rule_fars,
                   int32_t max_num_sentences, float silence_scale)
      : model(model),
        rule_fsts(rule_fsts),
        rule_fars(rule_fars),
        max_num_sentences(max_num_sentences),
        silence_scale(silence_scale) {}

  void Register(ParseOptions *po);
  bool Validate() const;

  // Like Validate(), for files given by a resource manager (Android asset
  // manager / OHOS native resource manager): paths are relative to the
  // resource root.
  template <typename Manager>
  bool Validate(Manager *mgr) const;

  std::string ToString() const;
};

struct GeneratedAudio {
  std::vector<float> samples;
  int32_t sample_rate = 0;

  // Silence means pause here.
  // If scale > 1, then it increases the duration of a pause
  // If scale < 1, then it reduces the duration of a pause
  GeneratedAudio ScaleSilence(float scale) const;
};

struct GenerationConfig {
  float silence_scale = 0.2;

  float speed = 1.0f;  // used only by some models.
  int32_t sid = 0;     // used only by models support multi-speakers

  std::vector<float> reference_audio;  // mono, [-1, 1]
  int32_t reference_sample_rate = 0;   // sample rate of reference_audio
  std::string reference_text;          // not all models require this
  int32_t num_steps = 5;               // number of steps in flow matching

  // model specific
  // Please see the Generate method of each model in ./offline-tts-xx-impl.h
  // e.g., in ./offline-tts-pocket-impl.h
  std::unordered_map<std::string, std::string> extra;

  // Not supported by ZipVoice. Among VITS models only Piper, Coqui, icefall
  // and inflect models accept it.
  std::vector<std::vector<int32_t>> phoneme_codepoints;

  // For models that use string-based tokens (e.g., Chinese pinyin like
  // "zhong1", "ang2"). Each inner vector is a sentence of token strings.
  // Among VITS models only Piper, Coqui, icefall and inflect models accept
  // it. ZipVoice takes the reference text from the first sentence and the
  // text to generate from the following ones, and still needs
  // reference_audio, reference_sample_rate and reference_text.
  //
  // Mutually exclusive with phoneme_codepoints: if both are set, a warning is
  // printed and generation fails with an empty result.
  std::vector<std::vector<std::string>> tokens;

  std::string GetExtraString(const std::string &key,
                             const std::string &def = "") const;

  int32_t GetExtraInt(const std::string &key, int32_t def) const;

  float GetExtraFloat(const std::string &key, float def) const;

  std::string ToString() const;
};

class OfflineTtsImpl;

// If the callback returns 0, then it stops generating
// if the callback returns 1, then it keeps generating
using GeneratedAudioCallback = std::function<int32_t(
    const float * /*samples*/, int32_t /*n*/, float /*progress*/)>;

class OfflineTts {
 public:
  ~OfflineTts();
  explicit OfflineTts(const OfflineTtsConfig &config);

  template <typename Manager>
  OfflineTts(Manager *mgr, const OfflineTtsConfig &config);

  // @param text A string containing words separated by spaces
  // @param sid Speaker ID. Used only for multi-speaker models, e.g., models
  //            trained using the VCTK dataset. It is not used for
  //            single-speaker models, e.g., models trained using the ljspeech
  //            dataset.
  // @param speed The speed for the generated speech. E.g., 2 means 2x faster.
  // @param callback If not NULL, it is called whenever config.max_num_sentences
  //                 sentences have been processed. Note that the passed
  //                 pointer `samples` for the callback might be invalidated
  //                 after the callback is returned, so the caller should not
  //                 keep a reference to it. The caller can copy the data if
  //                 he/she wants to access the samples after the callback
  //                 returns. The callback is called in the current thread.
  [[deprecated("Use Generate(text, GenerationConfig, callback) instead")]]
  GeneratedAudio Generate(const std::string &text, int64_t sid = 0,
                          float speed = 1.0,
                          GeneratedAudioCallback callback = nullptr) const;

  // @param text The string to be synthesized.
  // @param prompt_text The transcribe of `prompt_sampes`.
  // @param prompt_samples The prompt audio samples (mono PCM floats in [-1,1]).
  // @param sample_rate The sample rate of `prompt_audio` in Hz.
  // @param speed The speed for the generated speech. E.g., 2 means 2x faster.
  // @param num_steps The number of flow steps to generate the audio.
  // @param callback If not NULL, it is called whenever config.max_num_sentences
  //                 sentences have been processed. Note that the passed
  //                 pointer `samples` for the callback might be invalidated
  //                 after the callback is returned, so the caller should not
  //                 keep a reference to it. The caller can copy the data if
  //                 he/she wants to access the samples after the callback
  //                 returns. The callback is called in the current thread.
  [[deprecated("Use Generate(text, GenerationConfig, callback) instead")]]
  GeneratedAudio Generate(const std::string &text,
                          const std::string &prompt_text,
                          const std::vector<float> &prompt_samples,
                          int32_t sample_rate, float speed = 1.0,
                          int32_t num_steps = 4,
                          GeneratedAudioCallback callback = nullptr) const;

  GeneratedAudio Generate(const std::string &text,
                          const GenerationConfig &config,
                          GeneratedAudioCallback callback = nullptr) const;

  // Return the sample rate of the generated audio
  int32_t SampleRate() const;

  // Number of supported speakers.
  // If it supports only a single speaker, then it return 0 or 1.
  int32_t NumSpeakers() const;

  // Language/voice of the model, e.g., "en-us". Empty if not available.
  std::string Lang() const;

  // Return false if the model cannot convert the words of plain text to
  // tokens, e.g., because no lexicon is available. Generate() then drops the
  // words: the audio is empty or holds only characters that are tokens
  // themselves, such as punctuation. Provide a lexicon, or pass `tokens` or
  // `phoneme_codepoints` in GenerationConfig where the model accepts them.
  bool HasTextFrontend() const;

 private:
  std::unique_ptr<OfflineTtsImpl> impl_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_TTS_H_
