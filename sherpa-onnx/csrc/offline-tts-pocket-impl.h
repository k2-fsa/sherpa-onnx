// sherpa-onnx/csrc/offline-tts-pocket-impl.h
//
// Copyright (c)  2026  Xiaomi Corporation
#ifndef SHERPA_ONNX_CSRC_OFFLINE_TTS_POCKET_IMPL_H_
#define SHERPA_ONNX_CSRC_OFFLINE_TTS_POCKET_IMPL_H_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <ios>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fst/extensions/far/far.h"
#include "kaldifst/csrc/kaldi-fst-io.h"
#include "kaldifst/csrc/text-normalizer.h"
#include "sherpa-onnx/csrc/file-utils.h"
#include "sherpa-onnx/csrc/fst-utils.h"
#include "sherpa-onnx/csrc/macros.h"
#include "sherpa-onnx/csrc/math.h"
#include "sherpa-onnx/csrc/normal-data-generator.h"
#include "sherpa-onnx/csrc/offline-tts-impl.h"
#include "sherpa-onnx/csrc/offline-tts-pocket-model.h"
#include "sherpa-onnx/csrc/resample.h"
#include "sherpa-onnx/csrc/sentence-piece-tokenizer.h"
#include "sherpa-onnx/csrc/text-utils.h"

namespace sherpa_onnx {

class OfflineTtsPocketImpl : public OfflineTtsImpl {
 public:
  explicit OfflineTtsPocketImpl(const OfflineTtsConfig &config)
      : config_(config),
        model_(std::make_unique<OfflineTtsPocketModel>(config.model)) {
    InitTokenizer();

    cache_.SetCapacity(config.model.pocket.voice_embedding_cache_capacity);

    if (!config.rule_fsts.empty()) {
      std::vector<std::string> files;
      SplitStringToVector(config.rule_fsts, ",", false, &files);
      tn_list_.reserve(files.size());
      for (const auto &f : files) {
        if (config.model.debug) {
#if __OHOS__
          SHERPA_ONNX_LOGE("rule fst: %{public}s", f.c_str());
#else
          SHERPA_ONNX_LOGE("rule fst: %s", f.c_str());
#endif
        }
        tn_list_.push_back(std::make_unique<kaldifst::TextNormalizer>(f));
      }
    }

    if (!config.rule_fars.empty()) {
      if (config.model.debug) {
        SHERPA_ONNX_LOGE("Loading FST archives");
      }
      std::vector<std::string> files;
      SplitStringToVector(config.rule_fars, ",", false, &files);

      tn_list_.reserve(files.size() + tn_list_.size());

      for (const auto &f : files) {
        if (config.model.debug) {
#if __OHOS__
          SHERPA_ONNX_LOGE("rule far: %{public}s", f.c_str());
#else
          SHERPA_ONNX_LOGE("rule far: %s", f.c_str());
#endif
        }
        std::unique_ptr<fst::FarReader<fst::StdArc>> reader(
            fst::FarReader<fst::StdArc>::Open(f));
        for (; !reader->Done(); reader->Next()) {
          std::unique_ptr<fst::StdConstFst> r(
              fst::CastOrConvertToConstFst(reader->GetFst()->Copy()));

          tn_list_.push_back(
              std::make_unique<kaldifst::TextNormalizer>(std::move(r)));
        }
      }

      if (config.model.debug) {
        SHERPA_ONNX_LOGE("FST archives loaded!");
      }
    }
  }

  template <typename Manager>
  OfflineTtsPocketImpl(Manager *mgr, const OfflineTtsConfig &config)
      : config_(config),
        model_(std::make_unique<OfflineTtsPocketModel>(mgr, config.model)) {
    InitTokenizer(mgr);
    cache_.SetCapacity(config.model.pocket.voice_embedding_cache_capacity);

    if (!config.rule_fsts.empty()) {
      std::vector<std::string> files;
      SplitStringToVector(config.rule_fsts, ",", false, &files);
      tn_list_.reserve(files.size());
      for (const auto &f : files) {
        if (config.model.debug) {
#if __OHOS__
          SHERPA_ONNX_LOGE("rule fst: %{public}s", f.c_str());
#else
          SHERPA_ONNX_LOGE("rule fst: %s", f.c_str());
#endif
        }
        auto buf = ReadFile(mgr, f);
        std::istringstream is(std::string(buf.data(), buf.size()));
        tn_list_.push_back(std::make_unique<kaldifst::TextNormalizer>(is));
      }
    }

    if (!config.rule_fars.empty()) {
      std::vector<std::string> files;
      SplitStringToVector(config.rule_fars, ",", false, &files);
      tn_list_.reserve(files.size() + tn_list_.size());

      for (const auto &f : files) {
        if (config.model.debug) {
#if __OHOS__
          SHERPA_ONNX_LOGE("rule far: %{public}s", f.c_str());
#else
          SHERPA_ONNX_LOGE("rule far: %s", f.c_str());
#endif
        }

        auto buf = ReadFile(mgr, f);

        auto fsts = ReadFstsFromFar(buf);
        for (auto &r : fsts) {
          tn_list_.push_back(
              std::make_unique<kaldifst::TextNormalizer>(std::move(r)));
        }
      }  // for (const auto &f : files)
    }  // if (!config.rule_fars.empty())
  }

  int32_t SampleRate() const override { return 24000; }

  int32_t NumSpeakers() const override { return 1; }

  /**
   *
   * Supported extra parameters:
   *
   *  - max_frames, int, default estimated from the number of text tokens
   *    (at most 500)
   *  - frames_after_eos, int, default 5 for at most 4 words, 3 otherwise
   *  - min_frames_before_eos, int, default 0 (the reference uses 6)
   *  - eos_threshold, float, default -4
   *  - pad_with_spaces_for_short_inputs, bool, default false (the reference
   *    pads sentences with fewer than 5 words)
   *  - temperature, float, default 0.7
   *  - chunk_size, int, default 15
   *  - max_reference_audio_len, float, default 10, in seconds
   *  - max_char_in_sentence, int, default 200
   *  - min_char_in_sentence, int, default 30
   *  - seed, int, default -1
   */
  GeneratedAudio Generate(
      const std::string &_text, const GenerationConfig &gen_config,
      GeneratedAudioCallback callback = nullptr) const override {
    if (config_.model.debug) {
      SHERPA_ONNX_LOGE("%s", gen_config.ToString().c_str());
    }

    std::string text = _text;
    if (config_.model.debug) {
#if __OHOS__
      SHERPA_ONNX_LOGE("Raw text: %{public}s", text.c_str());
#else
      SHERPA_ONNX_LOGE("Raw text: %s", text.c_str());
#endif
      std::ostringstream os;
      os << "In bytes (hex):\n";
      const auto p = reinterpret_cast<const uint8_t *>(text.c_str());
      for (int32_t i = 0; i != text.size(); ++i) {
        os << std::setw(2) << std::setfill('0') << std::hex
           << static_cast<uint32_t>(p[i]) << " ";
      }
      os << "\n";

#if __OHOS__
      SHERPA_ONNX_LOGE("%{public}s", os.str().c_str());
#else
      SHERPA_ONNX_LOGE("%s", os.str().c_str());
#endif
    }

    if (!tn_list_.empty()) {
      for (const auto &tn : tn_list_) {
        text = tn->Normalize(text);
        if (config_.model.debug) {
#if __OHOS__
          SHERPA_ONNX_LOGE("After normalizing: %{public}s", text.c_str());
#else
          SHERPA_ONNX_LOGE("After normalizing: %s", text.c_str());
#endif
        }
      }
    }

    auto sentences = SplitByPunctuation(text);

    if (sentences.empty()) {
      return {};
    }

    int32_t max_char_in_sentence =
        gen_config.GetExtraInt("max_char_in_sentence", 200);

    int32_t min_char_in_sentence =
        gen_config.GetExtraInt("min_char_in_sentence", 30);

    sentences = MergeShortSentences(sentences, min_char_in_sentence);

    std::vector<std::string> final_chunks;
    for (const auto &s : sentences) {
      auto pieces = SplitLongSentence(s, max_char_in_sentence);
      final_chunks.insert(final_chunks.end(), pieces.begin(), pieces.end());
    }

    sentences = std::move(final_chunks);

    // Each chunk is generated on its own. Without an upper-case first letter
    // and a final period, the model often drops the first word or repeats
    // and garbles the last one.
    std::vector<std::string> prepared;
    prepared.reserve(sentences.size());
    for (const auto &s : sentences) {
      std::string p = PreparePocketTtsText(s);
      if (!p.empty()) {
        prepared.push_back(std::move(p));
      }
    }
    sentences = std::move(prepared);

    Ort::Value voice_embedding = GetVoiceEmbedding(gen_config);
    if (!voice_embedding) {
      return {};
    }

    GeneratedAudio result;
    result.sample_rate = SampleRate();

    const int32_t total = sentences.size();

    bool should_continue = true;

    for (int32_t i = 0; i < total && should_continue; ++i) {
      if (config_.model.debug) {
#if __OHOS__
        SHERPA_ONNX_LOGE("Processing %{public}d/%{public}d: %{public}s", i + 1,
                         total, sentences[i].c_str());
#else
        SHERPA_ONNX_LOGE("Processing %d/%d: %s", i + 1, total,
                         sentences[i].c_str());
#endif
      }
      GeneratedAudioCallback wrapped_cb = nullptr;

      if (callback) {
        wrapped_cb = [&, i](const float *samples, int32_t n,
                            float sentence_progress) -> bool {
          float global_progress = (i + sentence_progress) / total;

          return callback(samples, n, global_progress);
        };
      }

      GeneratedAudio cur = GenerateSingleSentence(sentences[i], gen_config,
                                                  View(&voice_embedding),
                                                  should_continue, wrapped_cb);

      if (cur.samples.empty()) {
        continue;
      }

      result.samples.insert(result.samples.end(), cur.samples.begin(),
                            cur.samples.end());
    }

    float silence_scale = gen_config.silence_scale;
    if (silence_scale != 1) {
      result = result.ScaleSilence(silence_scale);
    }

    return result;
  }

  static size_t ComputeHash(const float *p, size_t n) {
    size_t hash = 0;

    auto hash_combine = [](size_t &seed, size_t value) {
      seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
    };

    hash_combine(hash, n);

    for (size_t i = 0; i < n; ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &p[i], sizeof(float));
      hash_combine(hash, bits);
    }

    return hash;
  }

  // "true" is not understood by GetExtraInt()
  static bool PadWithSpacesForShortInputs(const GenerationConfig &gen_config) {
    std::string v = ToLowerCase(
        gen_config.GetExtraString("pad_with_spaces_for_short_inputs", "0"));
    return v == "1" || v == "true";
  }

  GeneratedAudio GenerateSingleSentence(
      const std::string &_text, const GenerationConfig &gen_config,
      Ort::Value voice_embedding, bool &should_continue,
      GeneratedAudioCallback callback = nullptr) const {
    // Like len(text.split()) in the reference implementation
    std::vector<std::string> words;
    SplitStringToVector(_text, " \t\n\r", true, &words);
    int32_t num_words = static_cast<int32_t>(words.size());

    std::string text = _text;

    // Optional, off by default. The reference implementation pads short
    // inputs with 8 spaces because the model does not perform well with very
    // few tokens. See
    // https://github.com/kyutai-labs/pocket-tts/blob/d51cfd84fb1d36f1480bcfa5dad98da6153dfb56/pocket_tts/models/text_chunking.py
    if (num_words < 5 && PadWithSpacesForShortInputs(gen_config)) {
      text = std::string(8, ' ') + text;
    }

    Ort::Value text_embedding = GetTextEmbedding(text);
    int32_t num_tokens = static_cast<int32_t>(
        text_embedding.GetTensorTypeAndShapeInfo().GetShape()[1]);

    // Voice, text and generated frames share the KV cache of lm_main
    int32_t max_gen_frames = std::numeric_limits<int32_t>::max();
    int32_t kv_capacity = model_->GetLmMainStateCapacity();
    if (kv_capacity > 0) {
      int32_t num_voice_frames = static_cast<int32_t>(
          voice_embedding.GetTensorTypeAndShapeInfo().GetShape()[1]);
      max_gen_frames = kv_capacity - num_voice_frames - num_tokens;
      if (max_gen_frames <= 0) {
        SHERPA_ONNX_LOGE(
            "Skip the sentence. The KV cache has %d positions, but the "
            "reference audio needs %d and the text needs %d. Please use a "
            "shorter text or a shorter max_reference_audio_len",
            kv_capacity, num_voice_frames, num_tokens);
        return {};
      }
    }

    auto lm_main_state = model_->GetLmMainInitState();

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    {
      std::array<int64_t, 3> empty_seq_shape = {1, 0, 32};

      Ort::Value empty_seq_tensor = Ort::Value::CreateTensor<float>(
          memory_info, nullptr, 0, empty_seq_shape.data(),
          empty_seq_shape.size());

      // voice conditioning
      // discard the return result
      RunLmMain(View(&empty_seq_tensor), std::move(voice_embedding),
                lm_main_state);

      // text conditioning
      // discard the return result
      RunLmMain(std::move(empty_seq_tensor), std::move(text_embedding),
                lm_main_state);
    }

    std::vector<float> cur(1 * 1 * 32, std::numeric_limits<float>::quiet_NaN());
    std::array<int64_t, 3> cur_shape = {1, 1, 32};

    int32_t num_steps = gen_config.num_steps;

    // Like _estimate_max_gen_len() in the reference implementation
    int32_t max_frames = gen_config.GetExtraInt("max_frames", -1);
    if (max_frames <= 0) {
      max_frames = std::min<int32_t>(
          static_cast<int32_t>(std::ceil((num_tokens / 3.0 + 2.0) * 12.5)),
          500);
    }

    // Do not run out of KV cache positions
    if (max_frames > max_gen_frames) {
      if (config_.model.debug) {
        SHERPA_ONNX_LOGE("Limit max_frames from %d to %d (KV cache size)",
                         max_frames, max_gen_frames);
      }
      max_frames = max_gen_frames;
    }

    // Same as the reference implementation
    int32_t frames_after_eos = gen_config.GetExtraInt("frames_after_eos", -1);
    if (frames_after_eos < 0) {
      frames_after_eos = num_words <= 4 ? 5 : 3;
    }

    // Optional, off by default. The reference implementation ignores EOS in
    // the first frames, because the EOS logit can already cross the threshold
    // before speech starts. See
    // https://github.com/kyutai-labs/pocket-tts/pull/319
    int32_t min_frames_before_eos =
        gen_config.GetExtraInt("min_frames_before_eos", 0);

    float eos_threshold = gen_config.GetExtraFloat("eos_threshold", -4.0f);

    float temperature = gen_config.GetExtraFloat("temperature", 0.7f);
    float stddev = std::sqrt(temperature);
    int32_t seed = gen_config.GetExtraInt("seed", -1);

    NormalDataGenerator normal_gen(0, stddev, seed);
    std::vector<float> noise(32, 0);
    std::array<int64_t, 2> noise_shape = {1, 32};

    Ort::Value noise_tensor =
        Ort::Value::CreateTensor(memory_info, noise.data(), noise.size(),
                                 noise_shape.data(), noise_shape.size());

    std::array<int64_t, 3> empty_text_shape = {1, 0, 1024};

    Ort::Value empty_text_tensor = Ort::Value::CreateTensor<float>(
        memory_info, nullptr, 0, empty_text_shape.data(),
        empty_text_shape.size());

    Ort::Value conditioning{nullptr};
    Ort::Value eos_logit{nullptr};

    std::vector<float> latent_list;
    int32_t eos_step = -1;
    int32_t frame_size = -1;
    bool reached_max_frames = true;
    for (int32_t step = 0; step < max_frames; ++step) {
      Ort::Value cur_tensor =
          Ort::Value::CreateTensor(memory_info, cur.data(), cur.size(),
                                   cur_shape.data(), cur_shape.size());

      std::tie(conditioning, eos_logit) = RunLmMain(
          std::move(cur_tensor), View(&empty_text_tensor), lm_main_state);
      const float *p_logit = eos_logit.GetTensorData<float>();

      if (eos_step < 0 && step >= min_frames_before_eos &&
          p_logit[0] > eos_threshold) {
        eos_step = step;
      }

      if (eos_step >= 0 && (step >= eos_step + frames_after_eos)) {
        reached_max_frames = false;
        break;
      }

      normal_gen.Fill(noise.data(), noise.size());

      Ort::Value latent =
          RunLmFlow(std::move(conditioning), View(&noise_tensor), num_steps);

      auto n = latent.GetTensorTypeAndShapeInfo().GetShape().back();
      if (frame_size == -1) {
        frame_size = n;
      }

      cur = {latent.GetTensorData<float>(), latent.GetTensorData<float>() + n};

      latent_list.insert(latent_list.end(), latent.GetTensorData<float>(),
                         latent.GetTensorData<float>() + n);
    }

    if (reached_max_frames && config_.model.debug) {
      SHERPA_ONNX_LOGE(
          "Reached max_frames %d (eos_step: %d, num_tokens: %d). The generated "
          "audio may be truncated.",
          max_frames, eos_step, num_tokens);
    }

    lm_main_state.values.clear();

    auto decoder_state = model_->GetMimiDecoderInitState();

    int32_t chunk_size = gen_config.GetExtraInt("chunk_size", 15);

    int32_t num_chunks = latent_list.size() / frame_size / chunk_size;
    std::array<int64_t, 3> chunk_shape = {1, chunk_size, frame_size};

    std::vector<float> audio_list;

    int32_t remaining_chunks =
        (latent_list.size() - num_chunks * chunk_size * frame_size) /
        frame_size;

    const float *p = latent_list.data();
    for (int32_t i = 0;
         (p < latent_list.data() + latent_list.size()) && should_continue;
         ++i) {
      int32_t this_chunk_size = chunk_size;
      if (i >= num_chunks) {
        this_chunk_size = remaining_chunks;
      }

      chunk_shape[1] = this_chunk_size;

      Ort::Value chunk_tensor = Ort::Value::CreateTensor(
          memory_info, const_cast<float *>(p), this_chunk_size * frame_size,
          chunk_shape.data(), chunk_shape.size());

      p += this_chunk_size * frame_size;

      Ort::Value out = RunMimiDecoder(std::move(chunk_tensor), decoder_state);

      auto n = out.GetTensorTypeAndShapeInfo().GetShape().back();

      if (callback) {
        should_continue =
            callback(out.GetTensorData<float>(), n,
                     (i + 1) * 1.0 / (num_chunks + !!remaining_chunks));
        // Caution(fangjun): out is freed when the callback returns, so users
        // should copy the data if they want to access the data after
        // the callback returns to avoid segmentation fault.
      }

      audio_list.insert(audio_list.end(), out.GetTensorData<float>(),
                        out.GetTensorData<float>() + n);
    }

    GeneratedAudio ans;
    ans.sample_rate = SampleRate();
    ans.samples = std::move(audio_list);

    return ans;
  }

 private:
  template <typename Manager>
  void InitTokenizer(Manager *mgr) {
    tokenizer_ = std::make_unique<SentencePieceTokenizer>(
        mgr, config_.model.pocket.vocab_json,
        config_.model.pocket.token_scores_json);
  }

  void InitTokenizer() {
    tokenizer_ = std::make_unique<SentencePieceTokenizer>(
        config_.model.pocket.vocab_json,
        config_.model.pocket.token_scores_json);
  }

  Ort::Value GetVoiceEmbedding(const GenerationConfig &gen_config) const {
    if (gen_config.reference_sample_rate <= 0) {
      SHERPA_ONNX_LOGE("reference_sample_rate %d is invalid.",
                       gen_config.reference_sample_rate);
      return Ort::Value{nullptr};
    }

    if (gen_config.reference_audio.empty()) {
      SHERPA_ONNX_LOGE("reference audio is empty");
      return Ort::Value{nullptr};
    }

    std::vector<float> reference_audio;

    const float *p_audio = nullptr;
    int32_t num_samples = 0;
    if (gen_config.reference_sample_rate != SampleRate()) {
      if (config_.model.debug) {
        SHERPA_ONNX_LOGE(
            "Creating a resampler:\n"
            "   in_sample_rate: %d\n"
            "   output_sample_rate: %d",
            gen_config.reference_sample_rate, SampleRate());
      }

      float min_freq =
          std::min<int32_t>(gen_config.reference_sample_rate, SampleRate());
      float lowpass_cutoff = 0.99 * 0.5 * min_freq;

      int32_t lowpass_filter_width = 6;
      auto resampler = std::make_unique<sherpa_onnx::LinearResample>(
          gen_config.reference_sample_rate, SampleRate(), lowpass_cutoff,
          lowpass_filter_width);

      resampler->Resample(gen_config.reference_audio.data(),
                          gen_config.reference_audio.size(), true,
                          &reference_audio);
      p_audio = reference_audio.data();
      num_samples = reference_audio.size();
    } else {
      p_audio = gen_config.reference_audio.data();
      num_samples = gen_config.reference_audio.size();
    }

    float max_reference_audio_len =
        gen_config.GetExtraFloat("max_reference_audio_len", 10);

    // in seconds

    int32_t max_len =
        static_cast<int32_t>(max_reference_audio_len * SampleRate());

    if (num_samples > max_len) {
      if (config_.model.debug) {
        SHERPA_ONNX_LOGE(
            "max_reference_audio_len is %.3f seconds. Given reference audio of "
            "%.3f seconds. Only the first %.3f seconds are used",
            max_reference_audio_len, num_samples * 1.0f / SampleRate(),
            max_reference_audio_len);
      }
      num_samples = max_len;
    }

    // Compute hash of reference audio for cache lookup
    size_t audio_hash = ComputeHash(p_audio, num_samples);

    auto cached_embedding = cache_.Get(audio_hash);
    if (cached_embedding) {
      if (config_.model.debug) {
        SHERPA_ONNX_LOGE("CACHE HIT: voice embedding (hash=%zu)", audio_hash);
      }
      // Create an owned tensor and copy data to avoid use-after-free
      auto result = Ort::Value::CreateTensor<float>(
          model_->Allocator(), cached_embedding->second.data(),
          cached_embedding->second.size());
      std::copy(cached_embedding->first.begin(), cached_embedding->first.end(),
                result.GetTensorMutableData<float>());
      return result;
    }

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 3> shape = {1, 1, num_samples};
    Ort::Value x =
        Ort::Value::CreateTensor(memory_info, const_cast<float *>(p_audio),
                                 num_samples, shape.data(), shape.size());

    Ort::Value result = model_->RunMimiEncoder(std::move(x));

    auto info = result.GetTensorTypeAndShapeInfo();
    auto result_shape = info.GetShape();
    size_t total = info.GetElementCount();
    const float *result_data = result.GetTensorData<float>();

    cache_.Put(audio_hash, std::vector<float>(result_data, result_data + total),
               std::move(result_shape));

    if (config_.model.debug) {
      SHERPA_ONNX_LOGE("CACHE MISS: cached embedding (hash=%zu, %zu floats)",
                       audio_hash, total);
    }

    return result;
  }

  Ort::Value GetTextEmbedding(const std::string &text) const {
    std::vector<int32_t> token_ids = tokenizer_->EncodeIds(text);
    if (config_.model.debug) {
      std::ostringstream os;
      os << "\ntoken_ids (len=" << token_ids.size() << "): ";
      for (auto i : token_ids) {
        os << i << " ";
      }
      os << "\n";

      auto tokens = tokenizer_->EncodeTokens(text);
      os << "tokens (len=" << tokens.size() << "):";
      for (const auto &t : tokens) {
        os << t << " ";
      }

      SHERPA_ONNX_LOGE("%s", os.str().c_str());
    }

    std::vector<int64_t> token_ids_i64 = {token_ids.begin(), token_ids.end()};

    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    std::array<int64_t, 2> shape = {1,
                                    static_cast<int64_t>(token_ids_i64.size())};

    Ort::Value x = Ort::Value::CreateTensor(memory_info, token_ids_i64.data(),
                                            token_ids_i64.size(), shape.data(),
                                            shape.size());
    return model_->RunTextConditioner(std::move(x));
  }

  // state is changed in-place
  std::pair<Ort::Value, Ort::Value> RunLmMain(Ort::Value seq,
                                              Ort::Value embedding,
                                              PocketLmMainState &state) const {
    std::tuple<Ort::Value, Ort::Value, PocketLmMainState> output =
        model_->RunLmMain(std::move(seq), std::move(embedding),
                          std::move(state));

    state = std::move(std::get<2>(output));

    return {std::move(std::get<0>(output)), std::move(std::get<1>(output))};
  }

  Ort::Value RunLmFlow(Ort::Value conditioning, Ort::Value noise,
                       int32_t num_steps) const {
    auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

    Ort::Value x = Clone(model_->Allocator(), &noise);

    std::array<int64_t, 2> shape = {1, 1};

    float dt = 1.0f / static_cast<float>(num_steps);

    float s = 0;
    float t = 0;

    Ort::Value s_tensor = Ort::Value::CreateTensor(memory_info, &s, 1,
                                                   shape.data(), shape.size());

    Ort::Value t_tensor = Ort::Value::CreateTensor(memory_info, &t, 1,
                                                   shape.data(), shape.size());

    for (int32_t i = 0; i < num_steps; ++i) {
      s = static_cast<float>(i) / static_cast<float>(num_steps);
      t = s + dt;

      Ort::Value out = model_->RunLmFlow(View(&conditioning), View(&s_tensor),
                                         View(&t_tensor), View(&x));

      auto n = out.GetTensorTypeAndShapeInfo().GetShape().back();

      ScaleAdd(out.GetTensorData<float>(), dt, n,
               x.GetTensorMutableData<float>());
    }

    return std::move(x);
  }

  // state is changed in-place
  Ort::Value RunMimiDecoder(Ort::Value latent,
                            PocketMimiDecoderState &state) const {
    std::pair<Ort::Value, PocketMimiDecoderState> output =
        model_->RunMimiDecoder(std::move(latent), std::move(state));

    state = std::move(output.second);

    return std::move(output.first);
  }

 private:
  OfflineTtsConfig config_;
  std::unique_ptr<OfflineTtsPocketModel> model_;
  std::vector<std::unique_ptr<kaldifst::TextNormalizer>> tn_list_;
  std::unique_ptr<SentencePieceTokenizer> tokenizer_;

  // Shared Thread-Safe LRU Cache for Voice Embeddings
  struct VoiceEmbeddingCache {
    using Embedding = std::pair<std::vector<float>, std::vector<int64_t>>;
    using EmbeddingPtr = std::shared_ptr<Embedding>;

   private:
    using ListNode = std::pair<size_t, EmbeddingPtr>;
    using ListIt = std::list<ListNode>::iterator;

    mutable std::mutex mutex_;
    size_t capacity_;

    // Front = most recently used
    std::list<ListNode> lru_list_;

    // Key -> iterator into lru_list_
    std::unordered_map<size_t, ListIt> map_;

   public:
    static constexpr size_t kDefaultCapacity = 50;

    explicit VoiceEmbeddingCache(size_t cap = kDefaultCapacity)
        : capacity_(cap) {}

    EmbeddingPtr Get(size_t key) {
      std::scoped_lock lock(mutex_);

      auto it = map_.find(key);
      if (it == map_.end()) {
        return nullptr;  // cache miss
      }

      // Move to front (most recently used)
      if (it->second != lru_list_.begin()) {
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
      }

      return it->second->second;  // copy shared_ptr
    }

    void Put(size_t key, std::vector<float> data, std::vector<int64_t> shape) {
      std::scoped_lock lock(mutex_);

      if (capacity_ == 0) {
        return;
      }

      auto it = map_.find(key);

      // If exists, update and move to front
      if (it != map_.end()) {
        it->second->second =
            std::make_shared<Embedding>(std::move(data), std::move(shape));

        if (it->second != lru_list_.begin()) {
          lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        }
        return;
      }

      // Evict if full
      if (lru_list_.size() >= capacity_) {
        auto &last = lru_list_.back();
        size_t last_key = last.first;

        map_.erase(last_key);
        lru_list_.pop_back();  // shared_ptr released here
      }

      // Insert new at front
      lru_list_.emplace_front(
          key, std::make_shared<Embedding>(std::move(data), std::move(shape)));

      map_[key] = lru_list_.begin();
    }

    void SetCapacity(int32_t cap) {
      if (cap < 0) {
        SHERPA_ONNX_LOGE(
            "voice_embedding_cache_capacity must be >= 0. Given: %d", cap);
        SHERPA_ONNX_EXIT(-1);
      }

      std::scoped_lock lock(mutex_);
      capacity_ = cap;

      while (lru_list_.size() > capacity_) {
        auto &last = lru_list_.back();
        size_t last_key = last.first;

        map_.erase(last_key);
        lru_list_.pop_back();
      }
    }

    size_t Size() const {
      std::scoped_lock lock(mutex_);
      return lru_list_.size();
    }

    void Clear() {
      std::scoped_lock lock(mutex_);
      map_.clear();
      lru_list_.clear();
    }
  };

  mutable VoiceEmbeddingCache cache_;
};

}  // namespace sherpa_onnx
#endif  // SHERPA_ONNX_CSRC_OFFLINE_TTS_POCKET_IMPL_H_
