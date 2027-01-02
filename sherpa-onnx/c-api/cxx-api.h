// sherpa-onnx/c-api/cxx-api.h
//
// Copyright (c)  2024  Xiaomi Corporation
/**
 * @file cxx-api.h
 * @brief Public C++ wrapper for the sherpa-onnx C API.
 *
 * This header provides a lightweight C++ interface on top of `c-api.h`. The
 * wrapper follows a few simple design rules:
 *
 * - Configuration objects are plain structs with `std::string`,
 *   `std::vector`, and default values
 * - Runtime handles are move-only RAII classes that automatically release the
 *   underlying C handle
 * - Result objects are copied into standard C++ containers so callers do not
 *   need to manage C-allocated memory manually
 * - The API mirrors the C API closely, while offering a more idiomatic C++
 *   surface
 *
 * Major feature families available in this file:
 *
 * - Streaming ASR
 * - Non-streaming ASR
 * - Non-streaming TTS
 * - Keyword spotting
 * - Offline and online speech enhancement
 * - VAD and circular buffering
 * - Linear resampling
 * - Version/file/WAVE helpers
 * - Offline and online punctuation
 * - Audio tagging
 * - Offline machine translation
 *
 * Typical usage pattern:
 *
 * 1. Fill a config struct
 * 2. Create the corresponding RAII wrapper with `Class::Create(...)`
 * 3. Check `wrapper.Get()` for success
 * 4. Feed audio or text, run inference, and retrieve results as C++ objects
 * 5. Let destructors clean up automatically
 *
 * Example programs are available in `cxx-api-examples/` and show concrete model
 * packages and end-to-end usage.
 */
#ifndef SHERPA_ONNX_C_API_CXX_API_H_
#define SHERPA_ONNX_C_API_CXX_API_H_

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "sherpa-onnx/c-api/c-api.h"

namespace sherpa_onnx::cxx {

// ============================================================================
// Streaming ASR
// ============================================================================
/** @brief Streaming transducer model files. */
struct OnlineTransducerModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
  /** Joiner ONNX model. */
  std::string joiner;
};

/** @brief Streaming Paraformer model files. */
struct OnlineParaformerModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
};

/** @brief Streaming Zipformer2 CTC model file. */
struct OnlineZipformer2CtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Streaming NeMo CTC model file. */
struct OnlineNemoCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Streaming T-One CTC model file. */
struct OnlineToneCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/**
 * @brief Exported Kaldi nnet3 (Vosk ONNX) model, shared by online/offline ASR.
 *
 * Feature settings, decoder options, and word symbols come from the exported
 * directory. No tokens file or decoding_method setting is needed.
 * @see online_asr_kaldi, offline_asr_kaldi
 */
struct KaldiModelConfig {
  /** Directory exported with scripts/vosk, containing am/, conf/, ivector/,
   * and graph/. A native Vosk model must first be exported to ONNX. */
  std::string model_dir;
};

/**
 * @brief Acoustic model configuration for streaming ASR.
 *
 * Configure exactly one model family. If multiple model families are set, one
 * of them will be chosen and the choice is implementation-defined.
 *
 * Example using
 * `sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20`:
 *
 * @code
 * OnlineModelConfig model;
 * model.transducer.encoder =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/"
 *     "encoder-epoch-99-avg-1.int8.onnx";
 * model.transducer.decoder =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/"
 *     "decoder-epoch-99-avg-1.onnx";
 * model.transducer.joiner =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/"
 *     "joiner-epoch-99-avg-1.int8.onnx";
 * model.tokens =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt";
 * model.num_threads = 1;
 * @endcode
 */
struct OnlineModelConfig {
  /** Streaming transducer configuration. */
  OnlineTransducerModelConfig transducer;
  /** Streaming Paraformer configuration. */
  OnlineParaformerModelConfig paraformer;
  /** Streaming Zipformer2 CTC configuration. */
  OnlineZipformer2CtcModelConfig zipformer2_ctc;
  /** Streaming NeMo CTC configuration. */
  OnlineNemoCtcModelConfig nemo_ctc;
  /** Streaming T-One CTC configuration. */
  OnlineToneCtcModelConfig t_one_ctc;
  /** Token file path. */
  std::string tokens;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Optional explicit model type hint. */
  std::string model_type;
  /** Modeling unit such as `"cjkchar"` or `"bpe"`. */
  std::string modeling_unit = "cjkchar";
  /** Optional BPE vocabulary. */
  std::string bpe_vocab;
  /** Optional in-memory token content. If non-empty, it is used instead of a
   * file. */
  std::string tokens_buf;
  /** Exported Kaldi nnet3 (Vosk ONNX) model configuration. */
  KaldiModelConfig kaldi;
};

/** @brief Feature extraction settings shared by ASR and KWS wrappers. */
struct FeatureConfig {
  /** Sample rate used for feature extraction. */
  int32_t sample_rate = 16000;
  /** Number of features per frame. */
  int32_t feature_dim = 80;
};

/** @brief Decoder graph configuration for online CTC + FST decoding. */
struct OnlineCtcFstDecoderConfig {
  /** FST graph file. */
  std::string graph;
  /** Maximum number of active states during search. */
  int32_t max_active = 3000;
};

/** @brief Homophone replacement resources used by some Chinese ASR setups. */
struct HomophoneReplacerConfig {
  /** Reserved field. Currently unused by the wrapper. */
  std::string dict_dir;
  /** Lexicon file used by the replacer. */
  std::string lexicon;
  /** Rule FST file used for replacement. */
  std::string rule_fsts;
};

/**
 * @brief Configuration for streaming ASR.
 *
 * Example:
 *
 * @code
 * OnlineRecognizerConfig config;
 * config.model_config.transducer.encoder =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/"
 *     "encoder-epoch-99-avg-1.int8.onnx";
 * config.model_config.transducer.decoder =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/"
 *     "decoder-epoch-99-avg-1.onnx";
 * config.model_config.transducer.joiner =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/"
 *     "joiner-epoch-99-avg-1.int8.onnx";
 * config.model_config.tokens =
 *     "./sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tokens.txt";
 * config.model_config.num_threads = 1;
 * config.hr.lexicon = "./lexicon.txt";
 * config.hr.rule_fsts = "./replace.fst";
 * @endcode
 */
struct OnlineRecognizerConfig {
  /** Feature extraction configuration. */
  FeatureConfig feat_config;
  /** Acoustic model configuration. */
  OnlineModelConfig model_config;

  /** Decoding method such as `"greedy_search"` or `"modified_beam_search"`. */
  std::string decoding_method = "greedy_search";

  /** Maximum number of active paths for beam-search-style decoding. */
  int32_t max_active_paths = 4;

  /** Enable endpoint detection. */
  bool enable_endpoint = false;

  /** Endpointing rule 1 trailing silence threshold in seconds. */
  float rule1_min_trailing_silence = 2.4;

  /** Endpointing rule 2 trailing silence threshold in seconds. */
  float rule2_min_trailing_silence = 1.2;

  /** Endpointing rule 3 minimum utterance length in seconds. */
  float rule3_min_utterance_length = 20;

  /** Optional hotword file. */
  std::string hotwords_file;

  /** Hotword boost score. */
  float hotwords_score = 1.5;

  /** Optional CTC+FST decoder configuration. */
  OnlineCtcFstDecoderConfig ctc_fst_decoder_config;
  /** Optional ITN rule FST archive. */
  std::string rule_fsts;
  /** Optional ITN rule FAR archive. */
  std::string rule_fars;
  /** Optional blank penalty applied during decoding. */
  float blank_penalty = 0;

  /** Optional in-memory hotword definitions. */
  std::string hotwords_buf;
  /** Optional homophone replacement configuration. */
  HomophoneReplacerConfig hr;
};

/** @brief Current streaming ASR result copied into C++ containers. */
struct OnlineRecognizerResult {
  /** Decoded text. */
  std::string text;
  /** Token sequence. */
  std::vector<std::string> tokens;
  /** Per-token timestamps in seconds. */
  std::vector<float> timestamps;
  /** JSON representation of the result. */
  std::string json;
};

/** @brief Mono PCM waveform used by the helper I/O functions. */
struct Wave {
  /** Samples normalized to `[-1, 1]`. */
  std::vector<float> samples;
  /** Sample rate in Hz. */
  int32_t sample_rate = 0;
};

/**
 * @brief Read a mono WAVE file into a C++ value object.
 *
 * On failure, the returned wave has `samples.empty() == true`.
 *
 * @param filename Input WAVE filename.
 * @return Decoded wave data.
 */
SHERPA_ONNX_API Wave ReadWave(const std::string &filename);

/**
 * @brief Write a mono WAVE file from a C++ value object.
 *
 * @param filename Output filename.
 * @param wave PCM samples and sample rate to write.
 * @return `true` on success; `false` on failure.
 */
SHERPA_ONNX_API bool WriteWave(const std::string &filename, const Wave &wave);

/**
 * @brief Base class for move-only RAII wrappers around C handles.
 *
 * Derived classes implement `Destroy(const T *) const` and inherit automatic
 * destruction, `Get()`, and `Release()`.
 */
template <typename Derived, typename T>
class SHERPA_ONNX_API MoveOnly {
 public:
  /** @brief Construct an empty wrapper. */
  MoveOnly() = default;
  /** @brief Construct a wrapper from a raw C handle. */
  explicit MoveOnly(const T *p) : p_(p) {}

  /** @brief Destroy the wrapped handle if present. */
  ~MoveOnly() { Destroy(); }

  MoveOnly(const MoveOnly &) = delete;

  MoveOnly &operator=(const MoveOnly &) = delete;

  MoveOnly(MoveOnly &&other) : p_(other.Release()) {}

  MoveOnly &operator=(MoveOnly &&other) {
    if (&other == this) {
      return *this;
    }

    Destroy();

    p_ = other.Release();

    return *this;
  }

  /** @brief Return the wrapped raw pointer without transferring ownership. */
  const T *Get() const { return p_; }

  /** @brief Release ownership of the wrapped raw pointer. */
  const T *Release() {
    const T *p = p_;
    p_ = nullptr;
    return p;
  }

 private:
  void Destroy() {
    if (p_ == nullptr) {
      return;
    }

    static_cast<Derived *>(this)->Destroy(p_);

    p_ = nullptr;
  }

 protected:
  const T *p_ = nullptr;
};

class SHERPA_ONNX_API OnlineStream
    : public MoveOnly<OnlineStream, SherpaOnnxOnlineStream> {
 public:
  /** @brief Wrap an existing C online stream handle. */
  explicit OnlineStream(const SherpaOnnxOnlineStream *p);

  /** @brief Append audio samples to the stream. */
  void AcceptWaveform(int32_t sample_rate, const float *samples,
                      int32_t n) const;

  /** @brief Indicate that no more input audio will be provided. */
  void InputFinished() const;

  /** @brief Set a per-stream string option. */
  void SetOption(const char *key, const char *value) const;
  /** @brief Get a per-stream string option. */
  const char *GetOption(const char *key) const;
  /** @brief Check whether a per-stream option exists. */
  int32_t HasOption(const char *key) const;

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOnlineStream *p) const;
};

/**
 * @brief RAII wrapper for a streaming recognizer.
 *
 * Example:
 *
 * @code
 * OnlineRecognizer recognizer = OnlineRecognizer::Create(config);
 * OnlineStream stream = recognizer.CreateStream();
 * stream.AcceptWaveform(wave.sample_rate, wave.samples.data(),
 *                       wave.samples.size());
 * stream.InputFinished();
 * while (recognizer.IsReady(&stream)) {
 *   recognizer.Decode(&stream);
 * }
 * auto result = recognizer.GetResult(&stream);
 * @endcode
 */
class SHERPA_ONNX_API OnlineRecognizer
    : public MoveOnly<OnlineRecognizer, SherpaOnnxOnlineRecognizer> {
 public:
  /** @brief Create a streaming recognizer from a config struct. */
  static OnlineRecognizer Create(const OnlineRecognizerConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOnlineRecognizer *p) const;

  /** @brief Create a stream that uses the recognizer's configured hotwords. */
  OnlineStream CreateStream() const;

  /** @brief Create a stream with inline hotwords. */
  OnlineStream CreateStream(const std::string &hotwords) const;

  /** @brief Check whether the given stream has enough data to decode. */
  bool IsReady(const OnlineStream *s) const;

  /** @brief Decode one ready stream. */
  void Decode(const OnlineStream *s) const;

  /** @brief Decode multiple ready streams in parallel. */
  void Decode(const OnlineStream *ss, int32_t n) const;

  /** @brief Return the current recognition result for a stream. */
  OnlineRecognizerResult GetResult(const OnlineStream *s) const;

  /** @brief Reset a stream after endpointing or utterance completion. */
  void Reset(const OnlineStream *s) const;

  /** @brief Check whether endpointing has triggered for a stream. */
  bool IsEndpoint(const OnlineStream *s) const;

 private:
  explicit OnlineRecognizer(const SherpaOnnxOnlineRecognizer *p);
};

// ============================================================================
// Non-streaming ASR
// ============================================================================
/** @brief Offline transducer model files. */
struct OfflineTransducerModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
  /** Joiner ONNX model. */
  std::string joiner;
};

/** @brief Offline Paraformer model file. */
struct OfflineParaformerModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline NeMo EncDec CTC model file. */
struct OfflineNemoEncDecCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline Whisper model configuration. */
struct OfflineWhisperModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
  /** Whisper language string such as `"en"` or `"zh"`. */
  std::string language;
  /** Task such as `"transcribe"` or `"translate"`. */
  std::string task = "transcribe";
  /** Optional tail paddings in samples. */
  int32_t tail_paddings = -1;
  /** Enable token timestamps in the result. */
  bool enable_token_timestamps = false;
  /** Enable segment timestamps in the result JSON. */
  bool enable_segment_timestamps = false;
};

/** @brief Offline Canary model configuration. */
struct OfflineCanaryModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
  /** Source language code. */
  std::string src_lang;
  /** Target language code. */
  std::string tgt_lang;
  /** Whether punctuation/casing is enabled by the model. */
  bool use_pnc = true;
};

/** @brief Offline Cohere Transcribe model configuration. */
struct OfflineCohereTranscribeModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
  /** Cohere language string such as `"en"` or `"zh"`. */
  std::string language;
  /** Whether punctuation is enabled by the model. */
  bool use_punct = true;
  /** Whether inverse text normalization is enabled. */
  bool use_itn = true;
};

/** @brief Offline FireRed ASR model files. */
struct OfflineFireRedAsrModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;
  /** Decoder ONNX model. */
  std::string decoder;
};

/** @brief Offline FireRed ASR CTC model file. */
struct OfflineFireRedAsrCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline w2v-BERT 2.0 CTC model file. */
struct OfflineW2vBertCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline TDNN model file. */
struct OfflineTdnnModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline SenseVoice model configuration. */
struct OfflineSenseVoiceModelConfig {
  /** Model ONNX file. */
  std::string model;
  /** Language hint. */
  std::string language;
  /** Enable inverse text normalization. */
  bool use_itn = false;
};

/** @brief Offline Dolphin model file. */
struct OfflineDolphinModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline Zipformer CTC model file. */
struct OfflineZipformerCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline WeNet CTC model file. */
struct OfflineWenetCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline omnilingual ASR CTC model file. */
struct OfflineOmnilingualAsrCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline MedASR CTC model file. */
struct OfflineMedAsrCtcModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief Offline Moonshine model configuration. */
struct OfflineMoonshineModelConfig {
  /** Preprocessor model file. */
  std::string preprocessor;
  /** Encoder model file. */
  std::string encoder;
  /** Uncached decoder model file. */
  std::string uncached_decoder;
  /** Cached decoder model file. */
  std::string cached_decoder;
  /** Merged decoder model file. */
  std::string merged_decoder;
};

/** @brief Offline FunASR Nano model configuration. */
struct OfflineFunASRNanoModelConfig {
  /** Encoder adaptor model file. */
  std::string encoder_adaptor;
  /** LLM model file. */
  std::string llm;
  /** Embedding model file. */
  std::string embedding;
  /** Tokenizer file. */
  std::string tokenizer;
  /** System prompt passed to the model. */
  std::string system_prompt = "You are a helpful assistant.";
  /** User prompt prefix passed to the model. */
  std::string user_prompt = "语音转写：";
  /** Maximum number of generated tokens. */
  int32_t max_new_tokens = 512;
  /** Sampling temperature. */
  float temperature = 1e-6f;
  /** Top-p sampling parameter. */
  float top_p = 0.8f;
  /** Random seed. */
  int32_t seed = 42;
  /** Language hint. */
  std::string language;
  /** Enable inverse text normalization. */
  bool itn = true;
  /** Optional hotwords string. */
  std::string hotwords;
};

/** @brief Offline Qwen3-ASR model configuration. */
struct OfflineQwen3ASRModelConfig {
  /** Conv-frontend ONNX model file. */
  std::string conv_frontend;
  /** Encoder ONNX model file. */
  std::string encoder;
  /** Decoder ONNX model file (KV cache). */
  std::string decoder;
  /** Tokenizer directory (e.g. containing `vocab.json`). */
  std::string tokenizer;
  /** Optional comma-separated hotwords (UTF-8, ASCII ','), e.g. @c
   * "foo,bar,baz". */
  std::string hotwords;
  /** Maximum total sequence length supported by the model. */
  int32_t max_total_len = 512;
  /** Maximum number of new tokens to generate. */
  int32_t max_new_tokens = 128;
  /** Sampling temperature. */
  float temperature = 1e-6f;
  /** Top-p (nucleus) sampling parameter. */
  float top_p = 0.8f;
  /** Random seed for reproducible sampling. */
  int32_t seed = 42;
};

/**
 * @brief Acoustic model configuration for offline ASR.
 *
 * Configure exactly one model family. If multiple model families are set, one
 * is chosen and the choice is implementation-defined.
 */
struct OfflineModelConfig {
  /** Offline transducer configuration. */
  OfflineTransducerModelConfig transducer;
  /** Offline Paraformer configuration. */
  OfflineParaformerModelConfig paraformer;
  /** Offline NeMo CTC configuration. */
  OfflineNemoEncDecCtcModelConfig nemo_ctc;
  /** Offline Whisper configuration. */
  OfflineWhisperModelConfig whisper;
  /** Offline TDNN configuration. */
  OfflineTdnnModelConfig tdnn;

  /** Token file. */
  std::string tokens;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
  /** Optional explicit model type hint. */
  std::string model_type;
  /** Modeling unit such as `"cjkchar"` or `"bpe"`. */
  std::string modeling_unit = "cjkchar";
  /** Optional BPE vocabulary. */
  std::string bpe_vocab;
  /** Telespeech CTC model file. */
  std::string telespeech_ctc;
  /** SenseVoice configuration. */
  OfflineSenseVoiceModelConfig sense_voice;
  /** Moonshine configuration. */
  OfflineMoonshineModelConfig moonshine;
  /** FireRed transducer configuration. */
  OfflineFireRedAsrModelConfig fire_red_asr;
  /** Dolphin configuration. */
  OfflineDolphinModelConfig dolphin;
  /** Zipformer CTC configuration. */
  OfflineZipformerCtcModelConfig zipformer_ctc;
  /** Canary configuration. */
  OfflineCanaryModelConfig canary;
  /** WeNet CTC configuration. */
  OfflineWenetCtcModelConfig wenet_ctc;
  /** Omnilingual ASR configuration. */
  OfflineOmnilingualAsrCtcModelConfig omnilingual;
  /** MedASR configuration. */
  OfflineMedAsrCtcModelConfig medasr;
  /** FunASR Nano configuration. */
  OfflineFunASRNanoModelConfig funasr_nano;
  /** FireRed CTC configuration. */
  OfflineFireRedAsrCtcModelConfig fire_red_asr_ctc;
  /** Qwen3-ASR configuration. */
  OfflineQwen3ASRModelConfig qwen3_asr;
  /** Cohere Transcribe configuration. */
  OfflineCohereTranscribeModelConfig cohere_transcribe;
  /** w2v-BERT 2.0 CTC configuration. */
  OfflineW2vBertCtcModelConfig w2v_bert_ctc;
  /** Exported Kaldi nnet3 (Vosk ONNX) model configuration. */
  KaldiModelConfig kaldi;
};

/** @brief Optional language-model rescoring configuration for offline ASR. */
struct OfflineLMConfig {
  /** LM model file. */
  std::string model;
  /** LM scale. */
  float scale = 1.0;
};

/** @brief Decoder graph configuration for offline CTC + FST decoding. */
struct OfflineCtcFstDecoderConfig {
  /** FST graph file. */
  std::string graph;
  /** Maximum number of active states during search. */
  int32_t max_active = 3000;
};

/**
 * @brief Configuration for offline ASR.
 *
 * Example using SenseVoice:
 *
 * @code
 * OfflineRecognizerConfig config;
 * config.model_config.sense_voice.model =
 *     "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17-int8/model.int8.onnx";
 * config.model_config.sense_voice.language = "auto";
 * config.model_config.sense_voice.use_itn = true;
 * config.model_config.tokens =
 *     "./sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17-int8/tokens.txt";
 * config.model_config.num_threads = 1;
 * @endcode
 *
 * Example using Parakeet TDT v2:
 *
 * @code
 * OfflineRecognizerConfig config;
 * config.model_config.transducer.encoder =
 *     "./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx";
 * config.model_config.transducer.decoder =
 *     "./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/decoder.int8.onnx";
 * config.model_config.transducer.joiner =
 *     "./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/joiner.int8.onnx";
 * config.model_config.tokens =
 *     "./sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/tokens.txt";
 * config.model_config.model_type = "nemo_transducer";
 * config.model_config.num_threads = 1;
 * @endcode
 */
struct OfflineRecognizerConfig {
  /** Feature extraction configuration. */
  FeatureConfig feat_config;
  /** Acoustic model configuration. */
  OfflineModelConfig model_config;
  /** Optional LM configuration. */
  OfflineLMConfig lm_config;

  /** Decoding method such as `"greedy_search"` or `"modified_beam_search"`. */
  std::string decoding_method = "greedy_search";
  /** Maximum number of active paths for beam-search-style decoding. */
  int32_t max_active_paths = 4;

  /** Optional hotword file. */
  std::string hotwords_file;

  /** Hotword boost score. */
  float hotwords_score = 1.5;
  /** Optional ITN rule FST archive. */
  std::string rule_fsts;
  /** Optional ITN rule FAR archive. */
  std::string rule_fars;
  /** Optional blank penalty applied during decoding. */
  float blank_penalty = 0;
  /** Optional homophone replacement configuration. */
  HomophoneReplacerConfig hr;
  /** Optional CTC+FST decoder configuration. */
  OfflineCtcFstDecoderConfig ctc_fst_decoder_config;
};

/** @brief Offline ASR result copied into C++ containers. */
struct OfflineRecognizerResult {
  /** Decoded text. */
  std::string text;
  /** Per-token timestamps in seconds when available. */
  std::vector<float> timestamps;
  /** Token sequence. */
  std::vector<std::string> tokens;
  /** JSON representation of the result. */
  std::string json;
  /** Detected language when provided by the model. */
  std::string lang;
  /** Detected emotion when provided by the model. */
  std::string emotion;
  /** Detected event when provided by the model. */
  std::string event;

  /** Non-empty only for TDT-style models. */
  std::vector<float> durations;
};

/** @brief RAII wrapper for an offline decoding stream. */
class SHERPA_ONNX_API OfflineStream
    : public MoveOnly<OfflineStream, SherpaOnnxOfflineStream> {
 public:
  /** @brief Wrap an existing C offline stream handle. */
  explicit OfflineStream(const SherpaOnnxOfflineStream *p);

  /** @brief Provide the complete waveform for offline decoding. */
  void AcceptWaveform(int32_t sample_rate, const float *samples,
                      int32_t n) const;

  /** @brief Set a per-stream string option. */
  void SetOption(const char *key, const char *value) const;
  /** @brief Get a per-stream string option. */
  const char *GetOption(const char *key) const;
  /** @brief Check whether a per-stream option exists. */
  int32_t HasOption(const char *key) const;

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineStream *p) const;
};

/**
 * @brief RAII wrapper for an offline recognizer.
 *
 * For most offline models, call `AcceptWaveform()` once per stream, then call
 * `Decode()` and `GetResult()`.
 */
class SHERPA_ONNX_API OfflineRecognizer
    : public MoveOnly<OfflineRecognizer, SherpaOnnxOfflineRecognizer> {
 public:
  /** @brief Create an offline recognizer from a config struct. */
  static OfflineRecognizer Create(const OfflineRecognizerConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineRecognizer *p) const;

  /** @brief Create a stream using the recognizer's configured hotwords. */
  OfflineStream CreateStream() const;

  /** @brief Create a stream with inline hotwords. */
  OfflineStream CreateStream(const std::string &hotwords) const;

  /** @brief Decode one offline stream. */
  void Decode(const OfflineStream *s) const;

  /** @brief Decode multiple offline streams in parallel. */
  void Decode(const OfflineStream *ss, int32_t n) const;

  /** @brief Return the copied recognition result for one stream. */
  OfflineRecognizerResult GetResult(const OfflineStream *s) const;

  /**
   * @brief Convenience wrapper that returns the result inside a shared pointer.
   *
   * This helper exists mainly for integration environments that prefer owning
   * pointers, such as Unreal Engine.
   */
  std::shared_ptr<OfflineRecognizerResult> GetResultPtr(
      const OfflineStream *s) const;

  /** @brief Update recognizer runtime configuration after creation. */
  void SetConfig(const OfflineRecognizerConfig &config) const;

 private:
  explicit OfflineRecognizer(const SherpaOnnxOfflineRecognizer *p);
};

// ============================================================================
// Forced alignment
// ============================================================================

/**
 * @brief Options of a forced aligner.
 */
struct ForcedAlignmentOptions {
  /**
   * Decoding beam used by the alignment search. Larger is more accurate
   * and slower. If set to 0, the default value 10 is used.
   */
  float beam = 10.0f;

  /**
   * Decoding beam used to retry failed alignments. If set to 0, the
   * default value 40 is used.
   */
  float retry_beam = 40.0f;

  /**
   * Transition-probability scale relative to the acoustics. If set to 0,
   * the default value 1 is used.
   */
  float transition_scale = 1.0f;

  /**
   * Scale of self-loop versus non-self-loop log probs relative to the
   * acoustics. If set to 0, the default value 0.1 is used.
   */
  float self_loop_scale = 0.1f;

  /**
   * Scaling factor for acoustic likelihoods. If set to 0, the default
   * value 0.1 is used.
   */
  float acoustic_scale = 0.1f;
};

/**
 * @brief Configuration of a forced aligner.
 */
struct ForcedAlignerConfig {
  /**
   * Directory of one forced-alignment acoustic model. Required files:
   *
   *   - meta.json: feature chain + silence/OOV parameters (parsed once at
   *     construction, field by field)
   *   - final.alimdl: the alignment model (kaldi format: TransitionModel +
   *     AmDiagGmm); note it is final.alimdl, NOT final.mdl
   *   - tree: the context dependency tree (ContextDependency)
   *   - lda.mat: required iff the feature chain is splice+LDA
   *   - phones.txt: optional phone table (falls back to the phones list in
   *     meta.json when missing)
   *
   * Other files of the upstream model bundles (final.mdl, phone_lm.fst,
   * graphemes.txt, rules.yaml, ...) are unused and ignored; missing
   * required files are reported by name.
   */
  std::string model_dir;

  /**
   * Path to the pronunciation dictionary used to build the lexicon FST.
   * One pronunciation per line:
   *
   *     key [probability columns ...] phone1 phone2 ...
   *
   * Probability columns (floating point numbers between the key and the
   * phones, e.g. MFA .dict files) are ignored. Several lines under one key
   * give several pronunciations of the same word/character and ALL are
   * kept: each pronunciation becomes a parallel path in the lexicon FST
   * and the acoustics pick the one used by the alignment. This is how
   * Chinese polyphones avoid text-level guessing.
   *
   * The key shape depends on the language: English = words, Chinese = hanzi
   * characters/phrases (hanzi-keyed), other languages = their writing
   * units. Multi-word phrases keep their combined readings: a multi-token
   * key writes one " || "-separated phone group per word/character
   * ("银行 || i n || h a ŋ"); single-token keys need no " || "
   * ("行 x a ŋ"). Words without a pronunciation are reported as
   * out-of-vocabulary and aligned as the model's OOV phone.
   *
   * Word intervals are recovered along the pronunciation path actually
   * taken by the alignment; they are not counted with the phone count of
   * the first pronunciation (pronunciations differ in length).
   *
   * The lexicon FST is not shipped with the model; it is built at load
   * time in kaldi dictionary form (optional silence + word output
   * symbols).
   */
  std::string lexicon;

  /**
   * Default alignment options; a stream can override any of them before
   * the alignment is computed.
   */
  ForcedAlignmentOptions options;

  /**
   * true to print debug information: model info while loading the model
   * and per-utterance alignment info in Compute().
   */
  bool debug = false;
};

/**
 * @brief One aligned interval: a phone in the "phones" tier or a word in
 *  the "words" tier.
 */
struct ForcedAlignmentInterval {
  /**
   * Start time in seconds.
   */
  float start = 0.0f;

  /**
   * End time in seconds.
   */
  float end = 0.0f;

  /**
   * The text of this interval: the word for a word interval, the phone
   * symbol for a phone interval. It is empty for a silence gap in the
   * "words" tier (Praat interval tiers must tile the full time range, so
   * the gaps between words are reported as intervals with empty text).
   */
  std::string text;
};

/**
 * @brief One tier of the alignment (phones or words).
 */
struct ForcedAlignmentTier {
  /**
   * Tier name: "phones" or "words"; it is never empty.
   */
  std::string name;

  /**
   * The aligned intervals of this tier, in time order.
   */
  std::vector<ForcedAlignmentInterval> intervals;
};

/**
 * @brief The result of ForcedAligner::Compute().
 *
 * tiers[0].name == "phones", tiers[1].name == "words".
 */
struct ForcedAlignmentResult {
  /**
   * Duration of the aligned audio in seconds.
   */
  float duration = 0.0f;

  /**
   * The whole alignment as a Praat TextGrid string; save it to a .TextGrid
   * file and open it with Praat (https://www.fon.hum.uva.nl/praat/) to
   * visualize the phone and word boundaries.
   */
  std::string textgrid;

  /**
   * The tiers of the alignment ("phones", "words"); empty for an empty
   * result.
   */
  std::vector<ForcedAlignmentTier> tiers;
};

/**
 * @brief RAII wrapper for a forced aligner.
 *
 * Given a wave and its transcript, it computes the start/end time of every
 * phone and word:
 *
 * @code
 * ForcedAlignerConfig config;
 * config.model_dir = "./english-mfa-v3.1.0";
 * config.lexicon = "./english-mfa-v3.1.0/lexicon.txt";
 *
 * ForcedAligner aligner = ForcedAligner::Create(config);
 * OfflineStream stream = aligner.CreateStream();
 *
 * // Optional: per-stream options, e.g. debug output of one utterance.
 * stream.SetOption("debug", "1");
 *
 * stream.AcceptWaveform(wave.sample_rate, wave.samples.data(),
 *                       static_cast<int32_t>(wave.samples.size()));
 * ForcedAlignmentResult result = aligner.Compute(stream, text);
 * @endcode
 */
class SHERPA_ONNX_API ForcedAligner
    : public MoveOnly<ForcedAligner, SherpaOnnxForcedAligner> {
 public:
  /**
   * @brief Create a forced aligner from a model directory and a
   *         pronunciation dictionary.
   */
  static ForcedAligner Create(const ForcedAlignerConfig &config);

  /**
   * @brief Destroy the wrapped C handle.
   */
  void Destroy(const SherpaOnnxForcedAligner *p) const;

  /**
   * @brief Create an utterance stream.
   *
   * Fill it with OfflineStream::AcceptWaveform(), then pass it to Compute().
   */
  OfflineStream CreateStream() const;

  /**
   * @brief Compute the alignment of one utterance.
   *
   * @param stream A stream created by CreateStream() and filled with a
   *               waveform.
   * @param text   The transcript of the whole utterance. Hanzi text is
   *               tokenized per character (multi-character dictionary keys
   *               give pronunciation context); anything else is split on
   *               whitespace. Punctuation is ignored.
   * @return The alignment result; empty (no tiers, empty textgrid) with a
   *         warning on stderr when the stream has no features, every word
   *         is out-of-vocabulary, or word boundaries cannot be recovered.
   */
  ForcedAlignmentResult Compute(const OfflineStream &stream,
                                const std::string &text) const;

 private:
  explicit ForcedAligner(const SherpaOnnxForcedAligner *p);
};

// ============================================================================
// Non-streaming TTS
// ============================================================================
/** @brief VITS model configuration. */
struct OfflineTtsVitsModelConfig {
  /** Acoustic model file. */
  std::string model;
  /** Lexicon file. */
  std::string lexicon;
  /** Token file. */
  std::string tokens;
  /**
   * Data directory such as `espeak-ng-data`.
   *
   * @deprecated Ignored since v2.0.0. Pass pre-phonemized input via
   * GenerationConfig::phoneme_codepoints (or ::tokens) instead.
   */
  std::string data_dir;
  /** Reserved field. Currently unused by the wrapper. */
  std::string dict_dir;

  /** VITS noise scale. */
  float noise_scale = 0.667;
  /** VITS noise scale for duration prediction. */
  float noise_scale_w = 0.8;
  /** Length scale. Values < 1 are faster; values > 1 are slower. */
  float length_scale = 1.0;
};

/** @brief Matcha model configuration. */
struct OfflineTtsMatchaModelConfig {
  /** Acoustic model file. */
  std::string acoustic_model;
  /** Vocoder model file. */
  std::string vocoder;
  /** Lexicon file. */
  std::string lexicon;
  /** Token file. */
  std::string tokens;
  /**
   * Data directory such as `espeak-ng-data`.
   *
   * @deprecated Ignored since v2.0.0. Pass pre-phonemized input via
   * GenerationConfig::phoneme_codepoints (or ::tokens) instead.
   */
  std::string data_dir;
  /** Reserved field. Currently unused by the wrapper. */
  std::string dict_dir;

  /** Matcha noise scale. */
  float noise_scale = 0.667;
  /** Length scale. Values < 1 are faster; values > 1 are slower. */
  float length_scale = 1.0;
};

/** @brief Kokoro model configuration. */
struct OfflineTtsKokoroModelConfig {
  /** Acoustic model file. */
  std::string model;
  /** Voices file. */
  std::string voices;
  /** Token file. */
  std::string tokens;
  /**
   * Data directory such as `espeak-ng-data`.
   *
   * @deprecated Ignored since v2.0.0. Pass pre-phonemized input via
   * GenerationConfig::phoneme_codepoints (or ::tokens) instead.
   */
  std::string data_dir;
  /** Reserved field. Currently unused by the wrapper. */
  std::string dict_dir;
  /** Optional lexicon file. */
  std::string lexicon;
  /** Language/voice family hint. */
  std::string lang;

  /** Length scale. Values < 1 are faster; values > 1 are slower. */
  float length_scale = 1.0;
};

/** @brief Kitten model configuration. */
struct OfflineTtsKittenModelConfig {
  /** Acoustic model file. */
  std::string model;
  /** Voices file. */
  std::string voices;
  /** Token file. */
  std::string tokens;
  /**
   * Data directory.
   *
   * @deprecated Ignored since v2.0.0. Pass pre-phonemized input via
   * GenerationConfig::phoneme_codepoints (or ::tokens) instead.
   */
  std::string data_dir;

  /** Length scale. Values < 1 are faster; values > 1 are slower. */
  float length_scale = 1.0;

  /** Lexicon file. */
  std::string lexicon;
};

/** @brief ZipVoice model configuration. */
struct OfflineTtsZipvoiceModelConfig {
  /** Token file. */
  std::string tokens;
  /** Encoder model file. */
  std::string encoder;
  /** Decoder model file. */
  std::string decoder;
  /** Vocoder model file. */
  std::string vocoder;
  /**
   * Data directory.
   *
   * @deprecated Ignored since v2.0.0. Pass pre-phonemized input via
   * GenerationConfig::phoneme_codepoints (or ::tokens) instead.
   */
  std::string data_dir;
  /** Lexicon file. */
  std::string lexicon;

  /** Feature scale. */
  float feat_scale = 0.1;
  /** Time shift. */
  float t_shift = 0.5;
  /** Target RMS. */
  float target_rms = 0.1;
  /** Guidance scale. */
  float guidance_scale = 1.0;
};

/** @brief Pocket TTS model configuration. */
struct OfflineTtsPocketModelConfig {
  /** Flow model file. */
  std::string lm_flow;
  /** Main language model file. */
  std::string lm_main;
  /** Encoder model file. */
  std::string encoder;
  /** Decoder model file. */
  std::string decoder;
  /** Text conditioner model file. */
  std::string text_conditioner;

  /** Vocabulary JSON file. */
  std::string vocab_json;
  /** Token scores JSON file. */
  std::string token_scores_json;
  /** Voice embedding cache size. */
  int32_t voice_embedding_cache_capacity = 50;
};

/** @brief Supertonic model configuration. */
struct OfflineTtsSupertonicModelConfig {
  /** Duration predictor model file. */
  std::string duration_predictor;
  /** Text encoder model file. */
  std::string text_encoder;
  /** Vector estimator model file. */
  std::string vector_estimator;
  /** Vocoder model file. */
  std::string vocoder;
  /** Model metadata JSON. */
  std::string tts_json;
  /** Unicode indexer resource. */
  std::string unicode_indexer;
  /** Voice style resource. */
  std::string voice_style;
};

/**
 * @brief Model configuration for offline TTS.
 *
 * Configure exactly one model family. If multiple model families are set, one
 * is chosen and the choice is implementation-defined.
 */
struct OfflineTtsModelConfig {
  /** VITS configuration. */
  OfflineTtsVitsModelConfig vits;
  /** Matcha configuration. */
  OfflineTtsMatchaModelConfig matcha;
  /** Kokoro configuration. */
  OfflineTtsKokoroModelConfig kokoro;
  /** Kitten configuration. */
  OfflineTtsKittenModelConfig kitten;
  /** ZipVoice configuration. */
  OfflineTtsZipvoiceModelConfig zipvoice;
  /** Pocket configuration. */
  OfflineTtsPocketModelConfig pocket;
  /** Supertonic configuration. */
  OfflineTtsSupertonicModelConfig supertonic;

  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Generation-time options for advanced TTS synthesis. */
struct GenerationConfig {
  /** Silence scale between sentences. */
  float silence_scale = 0.2;
  /** Speech speed. Used only by some models. */
  float speed = 1.0;
  /** Speaker ID for multi-speaker models. */
  int32_t sid = 0;
  /** Reference audio samples for zero-shot or voice-cloning models. */
  std::vector<float> reference_audio;
  /** Sample rate of `reference_audio`. */
  int32_t reference_sample_rate = 0;
  /** Optional reference text. Not all models require it. */
  std::string reference_text;
  /** Number of flow-matching steps when supported. */
  int32_t num_steps = 5;

  /** Model-specific extra attributes serialized to JSON internally. */
  std::unordered_map<std::string, std::string> extra;

  /**
   * Pre-phonemized input as Unicode codepoints.
   *
   * Phonemize the text yourself (for instance with piper_phonemize) and pass
   * the resulting codepoints here. When set, it is used in place of the `text`
   * argument. Leave empty to use `text` with a lexicon.
   *
   * Each inner vector is one sentence. Kokoro splits long sentences around
   * 400 tokens, preferring word or punctuation boundaries. It skips unknown
   * codepoints and logs them only when debug is enabled.
   */
  std::vector<std::vector<int32_t>> phoneme_codepoints;

  /**
   * Pre-tokenized input, e.g. Chinese pinyin like "zhong1".
   *
   * Each inner vector is one sentence.
   *
   * Mutually exclusive with `phoneme_codepoints`: if both are set, a warning
   * is printed and generation fails.
   */
  std::vector<std::vector<std::string>> tokens;
};

/** @brief Configuration for offline TTS. */
struct OfflineTtsConfig {
  /** Model configuration. */
  OfflineTtsModelConfig model;
  /** Optional ITN rule FST archive. */
  std::string rule_fsts;
  /** Optional ITN rule FAR archive. */
  std::string rule_fars;
  /** Sentence chunking limit for generation. */
  int32_t max_num_sentences = 1;
  /** Silence scale between generated sentences. */
  float silence_scale = 0.2;
};

/** @brief Generated audio returned by the C++ TTS wrapper. */
struct GeneratedAudio {
  /** Output samples normalized to `[-1, 1]`. */
  std::vector<float> samples;
  /** Output sample rate in Hz. */
  int32_t sample_rate = 0;
};

/**
 * @brief TTS progress callback.
 *
 * Return 1 to continue generating and 0 to stop early.
 */
using OfflineTtsCallback = int32_t (*)(const float *samples,
                                       int32_t num_samples, float progress,
                                       void *arg);

/**
 * @brief RAII wrapper for offline TTS.
 *
 * Example using Pocket TTS:
 *
 * @code
 * OfflineTtsConfig config;
 * config.model.pocket.lm_flow =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/lm_flow.int8.onnx";
 * config.model.pocket.lm_main =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/lm_main.int8.onnx";
 * config.model.pocket.encoder =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/encoder.onnx";
 * config.model.pocket.decoder =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/decoder.int8.onnx";
 * config.model.pocket.text_conditioner =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/text_conditioner.onnx";
 * config.model.pocket.vocab_json =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/vocab.json";
 * config.model.pocket.token_scores_json =
 *     "./sherpa-onnx-pocket-tts-int8-2026-01-26/token_scores.json";
 * @endcode
 */
class SHERPA_ONNX_API OfflineTts
    : public MoveOnly<OfflineTts, SherpaOnnxOfflineTts> {
 public:
  /** @brief Create an offline TTS engine. */
  static OfflineTts Create(const OfflineTtsConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineTts *p) const;

  /** @brief Return the output sample rate of generated audio. */
  int32_t SampleRate() const;

  /** @brief Return the number of supported speakers. */
  int32_t NumSpeakers() const;

  /** @brief Return the language/voice of the model, e.g., "en-us".
   *
   * Returns an empty string if such information is not available. */
  std::string Lang() const;

  /**
   * @brief Generate speech using the simple speaker-id and speed interface.
   *
   * This overload mirrors the legacy/simple TTS API. Prefer the
   * `GenerationConfig` overload for new code.
   */
  GeneratedAudio Generate(const std::string &text, int32_t sid = 0,
                          float speed = 1.0,
                          OfflineTtsCallback callback = nullptr,
                          void *arg = nullptr) const;

  /** @brief Generate speech using the advanced generation configuration. */
  GeneratedAudio Generate(const std::string &text,
                          const GenerationConfig &config,
                          OfflineTtsCallback callback = nullptr,
                          void *arg = nullptr) const;

  /** @brief Like Generate(), but returns a shared pointer to the result. */
  std::shared_ptr<GeneratedAudio> Generate2(
      const std::string &text, int32_t sid = 0, float speed = 1.0,
      OfflineTtsCallback callback = nullptr, void *arg = nullptr) const;

  /** @brief Like the advanced Generate() overload, but returns a shared
   * pointer. */
  std::shared_ptr<GeneratedAudio> Generate2(
      const std::string &text, const GenerationConfig &config,
      OfflineTtsCallback callback = nullptr, void *arg = nullptr) const;

 private:
  explicit OfflineTts(const SherpaOnnxOfflineTts *p);
};

// ============================================================
// For Keyword Spotter
// ============================================================

/** @brief Current keyword spotting result copied into C++ containers. */
struct KeywordResult {
  /** Triggered keyword text. */
  std::string keyword;
  /** Decoded token sequence. */
  std::vector<std::string> tokens;
  /** Per-token times in seconds from the start of the stream. */
  std::vector<float> timestamps;
  /** Zero because timestamps refer to the full stream. */
  float start_time = 0.0f;
  /** JSON representation of the result. */
  std::string json;
};

/** @brief Configuration for the C++ keyword spotting wrapper. */
struct KeywordSpotterConfig {
  /** Feature extraction configuration. */
  FeatureConfig feat_config;
  /** Streaming acoustic model configuration. */
  OnlineModelConfig model_config;
  /** Maximum number of active paths. */
  int32_t max_active_paths = 4;
  /** Number of trailing blanks required before finalizing a trigger. */
  int32_t num_trailing_blanks = 1;
  /** Finite per-token boost. Zero selects 1.0. */
  float keywords_score = 1.0f;
  /** Minimum mean token probability in [0, 1]. Zero selects 0.25. */
  float keywords_threshold = 0.25f;
  /** Keyword file. */
  std::string keywords_file;
  /** In-memory keyword definitions. */
  std::string keywords_buf;
};

/** @brief RAII wrapper for keyword spotting. */
class SHERPA_ONNX_API KeywordSpotter
    : public MoveOnly<KeywordSpotter, SherpaOnnxKeywordSpotter> {
 public:
  /** @brief Create a keyword spotter from a config struct. */
  static KeywordSpotter Create(const KeywordSpotterConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxKeywordSpotter *p) const;

  /** @brief Create a keyword stream using configured keywords. */
  OnlineStream CreateStream() const;

  /** @brief Create a keyword stream with inline extra or replacement keywords.
   */
  OnlineStream CreateStream(const std::string &keywords) const;

  /** @brief Check whether the stream has enough data to decode. */
  bool IsReady(const OnlineStream *s) const;

  /** @brief Decode one ready stream. */
  void Decode(const OnlineStream *s) const;

  /** @brief Decode multiple ready streams in parallel. */
  void Decode(const OnlineStream *ss, int32_t n) const;

  /** @brief Remove the oldest hit, even if unread, keeping later hits and
   * partial matches. With no pending hit, restart the encoder and search
   * at the current position. The stream clock continues in both cases. */
  void Reset(const OnlineStream *s) const;

  /** @brief Copy the oldest hit or return an empty keyword if none is pending.
   * Reads are stable until Reset or the next decode. Unread hits stay queued
   * without a size limit. After each decode, read and reset once per hit. */
  KeywordResult GetResult(const OnlineStream *s) const;

 private:
  explicit KeywordSpotter(const SherpaOnnxKeywordSpotter *p);
};

/** @brief GTCRN speech denoiser model configuration. */
struct OfflineSpeechDenoiserGtcrnModelConfig {
  /** Model ONNX file. */
  std::string model;
};

/** @brief DPDFNet speech denoiser model configuration. */
struct OfflineSpeechDenoiserDpdfNetModelConfig {
  /** Model ONNX file. */
  std::string model;
  /** Offline attenuation limit in dB. 0 disables it. */
  float attenuation_limit_db = 0.0f;
};

/**
 * @brief VoxLock target-speaker voice isolation model configuration.
 *
 * VoxLock keeps the voice of one speaker (the caller) and removes other
 * voices. The model is from https://github.com/arbazsiddiqui/voxlock
 */
struct OfflineSpeechDenoiserVoxLockModelConfig {
  /** Path to the VoxLock enroll model, e.g., `enroll.onnx`. */
  std::string enroll_model;
  /** Path to the VoxLock chunk model, e.g., `chunk.onnx`. */
  std::string chunk_model;
  /**
   * Optional. Path to a wave file with at least 3 seconds of the caller's
   * voice. From a longer file, the loudest 3 seconds within the first 30
   * seconds are used. A file that is shorter or cannot be read is ignored,
   * as if it were empty. If empty or ignored, the voice sample is taken from
   * the input audio; see the C API docs for the offline/online fallbacks.
   */
  std::string voice_sample;
};

/**
 * @brief Speech denoiser model configuration.
 *
 * Configure exactly one model family. If multiple model families are set, one
 * is chosen and the choice is implementation-defined.
 */
struct OfflineSpeechDenoiserModelConfig {
  /** GTCRN configuration. */
  OfflineSpeechDenoiserGtcrnModelConfig gtcrn;
  /** DPDFNet configuration. */
  OfflineSpeechDenoiserDpdfNetModelConfig dpdfnet;
  /** VoxLock configuration. */
  OfflineSpeechDenoiserVoxLockModelConfig voxlock;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Configuration for offline speech denoising. */
struct OfflineSpeechDenoiserConfig {
  /** Model configuration. */
  OfflineSpeechDenoiserModelConfig model;
};

/** @brief Denoised waveform returned by speech enhancement wrappers. */
struct DenoisedAudio {
  /** Output samples normalized to `[-1, 1]`. */
  std::vector<float> samples;
  /** Output sample rate in Hz. */
  int32_t sample_rate = 0;
};

/** @brief RAII wrapper for offline speech denoising. */
class SHERPA_ONNX_API OfflineSpeechDenoiser
    : public MoveOnly<OfflineSpeechDenoiser, SherpaOnnxOfflineSpeechDenoiser> {
 public:
  /** @brief Create an offline speech denoiser. */
  static OfflineSpeechDenoiser Create(
      const OfflineSpeechDenoiserConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineSpeechDenoiser *p) const;

  /** @brief Run denoising on a complete waveform. */
  DenoisedAudio Run(const float *samples, int32_t n, int32_t sample_rate) const;

  /** @brief Return the expected input sample rate. */
  int32_t GetSampleRate() const;

  /** @brief Set a PCM voice sample for VoxLock. */
  bool SetVoiceSample(const float *samples, int32_t n,
                      int32_t sample_rate) const;

 private:
  explicit OfflineSpeechDenoiser(const SherpaOnnxOfflineSpeechDenoiser *p);
};

/** @brief Configuration for online speech denoising. */
struct OnlineSpeechDenoiserConfig {
  /** Model configuration. */
  OfflineSpeechDenoiserModelConfig model;
};

/** @brief RAII wrapper for online speech denoising. */
class SHERPA_ONNX_API OnlineSpeechDenoiser
    : public MoveOnly<OnlineSpeechDenoiser, SherpaOnnxOnlineSpeechDenoiser> {
 public:
  /** @brief Create an online speech denoiser. */
  static OnlineSpeechDenoiser Create(const OnlineSpeechDenoiserConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOnlineSpeechDenoiser *p) const;

  /** @brief Process one chunk of streaming audio. */
  DenoisedAudio Run(const float *samples, int32_t n, int32_t sample_rate) const;

  /** @brief Flush buffered audio and reset the denoiser. */
  DenoisedAudio Flush() const;

  /** @brief Reset the denoiser for a new stream. */
  void Reset() const;

  /** @brief Set a PCM voice sample for VoxLock. */
  bool SetVoiceSample(const float *samples, int32_t n,
                      int32_t sample_rate) const;

  /** @brief Return the expected input sample rate. */
  int32_t GetSampleRate() const;

  /** @brief Return the recommended frame shift in samples for streaming input.
   */
  int32_t GetFrameShiftInSamples() const;

 private:
  explicit OnlineSpeechDenoiser(const SherpaOnnxOnlineSpeechDenoiser *p);
};

// ==============================
// VAD
// ==============================

/** @brief Silero VAD model configuration. */
struct SileroVadModelConfig {
  /** Model ONNX file. */
  std::string model;
  /** Detection threshold. */
  float threshold = 0.5;
  /** Minimum silence duration in seconds. */
  float min_silence_duration = 0.5;
  /** Minimum speech duration in seconds. */
  float min_speech_duration = 0.25;
  /** Window size in samples. */
  int32_t window_size = 512;
  /** Maximum speech duration in seconds before forced split. */
  float max_speech_duration = 20;
};

/** @brief Ten VAD model configuration. */
struct TenVadModelConfig {
  /** Model ONNX file. */
  std::string model;
  /** Detection threshold. */
  float threshold = 0.5;
  /** Minimum silence duration in seconds. */
  float min_silence_duration = 0.5;
  /** Minimum speech duration in seconds. */
  float min_speech_duration = 0.25;
  /** Window size in samples. */
  int32_t window_size = 256;
  /** Maximum speech duration in seconds before forced split. */
  float max_speech_duration = 20;
};

/** @brief FireRed VAD model configuration. */
struct FireRedVadModelConfig {
  /** Model ONNX file. */
  std::string model;
  /** Detection threshold. */
  float threshold = 0.5;
  /** Minimum silence duration in seconds. */
  float min_silence_duration = 0.25;
  /** Minimum speech duration in seconds. */
  float min_speech_duration = 0.25;
  /** Maximum speech duration in seconds before forced split. */
  float max_speech_duration = 20;
};

/**
 * @brief VAD model configuration.
 *
 * Configure exactly one model family. If multiple model families are set, one
 * is chosen and the choice is implementation-defined.
 */
struct VadModelConfig {
  /** Silero VAD configuration. */
  SileroVadModelConfig silero_vad;
  /** Ten VAD configuration. */
  TenVadModelConfig ten_vad;
  /** FireRed VAD configuration. */
  FireRedVadModelConfig fire_red_vad;

  /**
   * @deprecated The loaded VAD model determines its sample rate from metadata;
   * this field is retained for source compatibility and ignored.
   */
  int32_t sample_rate = 16000;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
  /** Enable verbose debug logging. */
  bool debug = false;
};

/** @brief One speech segment produced by the VAD wrapper. */
struct SpeechSegment {
  /** Start sample index relative to the processed audio timeline.
   *
   * It is an absolute position and keeps increasing during the lifetime of
   * a detector, so it is 64-bit. */
  int64_t start = 0;
  /** Speech samples for the segment. */
  std::vector<float> samples;
};

/** @brief RAII wrapper for the circular buffer helper used by VAD. */
class SHERPA_ONNX_API CircularBuffer
    : public MoveOnly<CircularBuffer, SherpaOnnxCircularBuffer> {
 public:
  /** @brief Create a circular buffer with the given capacity in samples. */
  static CircularBuffer Create(int32_t capacity);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxCircularBuffer *p) const;

  /** @brief Append samples to the buffer. */
  void Push(const float *p, int32_t n) const;

  /** @brief Copy a contiguous span from the buffer. */
  std::vector<float> Get(int64_t start_index, int32_t n) const;

  /** @brief Remove samples from the head of the buffer. */
  void Pop(int32_t n) const;

  /** @brief Return the number of stored samples. */
  int32_t Size() const;

  /** @brief Return the current head index. */
  int64_t Head() const;

  /** @brief Reset the buffer to empty. */
  void Reset() const;

 private:
  explicit CircularBuffer(const SherpaOnnxCircularBuffer *p);
};

/**
 * @brief RAII wrapper for voice activity detection.
 *
 * Create an `OnlineStream` for each audio stream. Feed it with
 * `OnlineStream::AcceptWaveform()`, process ready windows, and drain completed
 * segments with the overloads that take the stream. `Process()` updates the
 * detection state and segment queue, so query `IsDetected()` and drain segments
 * after each `Process()` call:
 *
 * @code
 * auto stream = vad.CreateStream();
 * stream.AcceptWaveform(sample_rate, samples, n);
 * while (vad.IsReady(&stream)) {
 *   vad.Process(&stream);
 *   while (!vad.IsEmpty(&stream)) {
 *     auto segment = vad.Front(&stream);
 *     vad.Pop(&stream);
 *   }
 * }
 * vad.Flush(&stream);
 * while (vad.IsReady(&stream) || !vad.IsEmpty(&stream)) {
 *   if (vad.IsReady(&stream)) {
 *     vad.Process(&stream);
 *   }
 *   while (!vad.IsEmpty(&stream)) {
 *     auto segment = vad.Front(&stream);
 *     vad.Pop(&stream);
 *   }
 * }
 * @endcode
 *
 * `Flush()` on the stream finalizes any remaining speech and queued segments
 * can then be drained the same way.
 *
 * The deprecated no-stream overloads use a private default stream that is
 * created on their first use. That stream is independent of streams returned
 * by `CreateStream()`.
 */
class SHERPA_ONNX_API VoiceActivityDetector
    : public MoveOnly<VoiceActivityDetector, SherpaOnnxVoiceActivityDetector> {
 public:
  VoiceActivityDetector(VoiceActivityDetector &&other) noexcept;
  VoiceActivityDetector &operator=(VoiceActivityDetector &&other) noexcept;

  /** @brief Create a VAD instance. */
  static VoiceActivityDetector Create(const VadModelConfig &config,
                                      float buffer_size_in_seconds);

  /** @brief Get the loaded VAD model's sample rate in Hz. */
  int32_t SampleRate() const;

  /** @brief Create an independent stream for VAD processing. */
  OnlineStream CreateStream() const;

  /** @brief Check whether the stream has a VAD model window ready. */
  bool IsReady(const OnlineStream *stream) const;

  /** @brief Process one ready model window. */
  void Process(const OnlineStream *stream) const;

  /** @brief Check whether the stream has no completed segments queued. */
  bool IsEmpty(const OnlineStream *stream) const;

  /** @brief Check whether speech is currently active in the stream. */
  bool IsDetected(const OnlineStream *stream) const;

  /** @brief Remove the first completed segment from the stream queue. */
  void Pop(const OnlineStream *stream) const;

  /** @brief Remove all completed segments from the stream queue. */
  void Clear(const OnlineStream *stream) const;

  /** @brief Copy the first completed segment, or return an empty segment. */
  SpeechSegment Front(const OnlineStream *stream) const;

  /** @brief Copy the ongoing segment, or return an empty segment. */
  SpeechSegment CurrentSegment(const OnlineStream *stream) const;

  /** @brief Reset detection state for the stream. */
  void Reset(const OnlineStream *stream) const;

  /** @brief Finish input and finalize the last segment in the stream. */
  void Flush(const OnlineStream *stream) const;

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxVoiceActivityDetector *p) const;

  /**
   * @brief Feed audio to the legacy detector-owned stream.
   * @deprecated Use `OnlineStream::AcceptWaveform()` with `CreateStream()`.
   */
  [[deprecated("Use OnlineStream::AcceptWaveform() with CreateStream()")]]
  void AcceptWaveform(const float *samples, int32_t n) const;

  /**
   * @brief Check the legacy detector-owned segment queue.
   * @deprecated Use `IsEmpty(stream)`.
   */
  [[deprecated("Use IsEmpty(stream)")]] bool IsEmpty() const;

  /**
   * @brief Check activity in the legacy detector-owned stream.
   * @deprecated Use `IsDetected(stream)`.
   */
  [[deprecated("Use IsDetected(stream)")]] bool IsDetected() const;

  /**
   * @brief Remove a segment from the legacy detector-owned queue.
   * @deprecated Use `Pop(stream)`.
   */
  [[deprecated("Use Pop(stream)")]] void Pop() const;

  /**
   * @brief Clear the legacy detector-owned segment queue.
   * @deprecated Use `Clear(stream)`.
   */
  [[deprecated("Use Clear(stream)")]] void Clear() const;

  /**
   * @brief Return a segment from the legacy detector-owned queue.
   * @deprecated Use `Front(stream)`.
   */
  [[deprecated("Use Front(stream)")]] SpeechSegment Front() const;

  /**
   * @brief Return the front legacy segment in a shared pointer.
   * @deprecated Use `Front(stream)` and manage the returned value directly.
   */
  [[deprecated("Use Front(stream)")]]
  std::shared_ptr<SpeechSegment> FrontPtr() const;

  /**
   * @brief Reset the legacy detector-owned stream.
   * @deprecated Use `Reset(stream)`.
   */
  [[deprecated("Use Reset(stream)")]] void Reset() const;

  /**
   * @brief Flush the legacy detector-owned stream.
   * @deprecated Use `Flush(stream)`.
   */
  [[deprecated("Use Flush(stream)")]] void Flush() const;

 private:
  explicit VoiceActivityDetector(const SherpaOnnxVoiceActivityDetector *p);
  const OnlineStream *GetDefaultStream() const;

  mutable OnlineStream default_stream_;
};

/** @brief RAII wrapper for linear resampling. */
class SHERPA_ONNX_API LinearResampler
    : public MoveOnly<LinearResampler, SherpaOnnxLinearResampler> {
 public:
  /** @brief Construct an empty wrapper. */
  LinearResampler() = default;
  /** @brief Create a linear resampler. */
  static LinearResampler Create(int32_t samp_rate_in_hz,
                                int32_t samp_rate_out_hz,
                                float filter_cutoff_hz, int32_t num_zeros);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxLinearResampler *p) const;

  /** @brief Reset the resampler state. */
  void Reset() const;

  /** @brief Resample one chunk of input audio. */
  std::vector<float> Resample(const float *input, int32_t input_dim,
                              bool flush) const;

  /** @brief Return the input sample rate in Hz. */
  int32_t GetInputSamplingRate() const;
  /** @brief Return the output sample rate in Hz. */
  int32_t GetOutputSamplingRate() const;

 private:
  explicit LinearResampler(const SherpaOnnxLinearResampler *p);
};

/** @brief Return the sherpa-onnx version string as a C++ string. */
SHERPA_ONNX_API std::string GetVersionStr();
/** @brief Return the build Git SHA1 as a C++ string. */
SHERPA_ONNX_API std::string GetGitSha1();
/** @brief Return the build Git date as a C++ string. */
SHERPA_ONNX_API std::string GetGitDate();
/** @brief Return the onnxruntime version string as a C++ string. */
SHERPA_ONNX_API std::string GetOnnxruntimeVersionStr();
/** @brief Return `true` if a file exists. */
SHERPA_ONNX_API bool FileExists(const std::string &filename);

// ============================================================================
// Offline Punctuation
// ============================================================================
/** @brief Offline punctuation model configuration. */
struct OfflinePunctuationModelConfig {
  /** Model file. */
  std::string ct_transformer;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Configuration for offline punctuation. */
struct OfflinePunctuationConfig {
  /** Model configuration. */
  OfflinePunctuationModelConfig model;
};

/** @brief RAII wrapper for offline punctuation restoration. */
class SHERPA_ONNX_API OfflinePunctuation
    : public MoveOnly<OfflinePunctuation, SherpaOnnxOfflinePunctuation> {
 public:
  /** @brief Create an offline punctuation model. */
  static OfflinePunctuation Create(const OfflinePunctuationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflinePunctuation *p) const;

  /** @brief Add punctuation to a complete input text. */
  std::string AddPunctuation(const std::string &text) const;

 private:
  explicit OfflinePunctuation(const SherpaOnnxOfflinePunctuation *p);
};

// ============================================================================
// Online Punctuation
// ============================================================================
/** @brief Online punctuation model configuration. */
struct OnlinePunctuationModelConfig {
  /** Model file. */
  std::string cnn_bilstm;
  /** BPE vocabulary file. */
  std::string bpe_vocab;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Configuration for online punctuation. */
struct OnlinePunctuationConfig {
  /** Model configuration. */
  OnlinePunctuationModelConfig model;
};

/** @brief RAII wrapper for online punctuation restoration. */
class SHERPA_ONNX_API OnlinePunctuation
    : public MoveOnly<OnlinePunctuation, SherpaOnnxOnlinePunctuation> {
 public:
  /** @brief Create an online punctuation model. */
  static OnlinePunctuation Create(const OnlinePunctuationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOnlinePunctuation *p) const;

  /** @brief Add punctuation to one input text chunk. */
  std::string AddPunctuation(const std::string &text) const;

 private:
  explicit OnlinePunctuation(const SherpaOnnxOnlinePunctuation *p);
};

// ============================================================================
// Audio tagging
// ============================================================================
/** @brief Zipformer audio-tagging model configuration. */
struct OfflineZipformerAudioTaggingModelConfig {
  /** Model file. */
  std::string model;
};

/**
 * @brief Audio-tagging model configuration.
 *
 * Configure exactly one model family. If multiple model families are set, one
 * is chosen and the choice is implementation-defined.
 */
struct AudioTaggingModelConfig {
  /** Zipformer model configuration. */
  OfflineZipformerAudioTaggingModelConfig zipformer;
  /** Alternative CED model file. */
  std::string ced;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Configuration for audio tagging. */
struct AudioTaggingConfig {
  /** Model configuration. */
  AudioTaggingModelConfig model;
  /** CSV file containing label names. */
  std::string labels;
  /** Default number of results to return. */
  int32_t top_k = 5;
};

/** @brief One audio-tagging event returned by the C++ wrapper. */
struct AudioEvent {
  /** Event label. */
  std::string name;
  /** Class index. */
  int32_t index;
  /** Probability or confidence score. */
  float prob;
};

/** @brief RAII wrapper for audio tagging. */
class SHERPA_ONNX_API AudioTagging
    : public MoveOnly<AudioTagging, SherpaOnnxAudioTagging> {
 public:
  /** @brief Create an audio tagger. */
  static AudioTagging Create(const AudioTaggingConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxAudioTagging *p) const;

  /** @brief Create an offline stream for tagging. */
  OfflineStream CreateStream() const;
  /**
   * @brief Run audio tagging and return copied results.
   *
   * When `top_k == -1`, the wrapper uses `config.top_k`. When `top_k > 0`,
   * that argument overrides the configured default.
   */
  std::vector<AudioEvent> Compute(const OfflineStream *s, int32_t top_k = -1);

  /** @brief Like Compute(), but returns the result vector in a shared pointer.
   */
  std::shared_ptr<std::vector<AudioEvent>> ComputePtr(const OfflineStream *s,
                                                      int32_t top_k = -1);

 private:
  explicit AudioTagging(const SherpaOnnxAudioTagging *p);
};

// ==============================
// Source Separation
// ==============================

/** @brief Spleeter source-separation model configuration. */
struct OfflineSourceSeparationSpleeterModelConfig {
  /** Path to the vocals ONNX model. */
  std::string vocals;
  /** Path to the accompaniment ONNX model. */
  std::string accompaniment;
};

/** @brief UVR (MDX-Net) source-separation model configuration. */
struct OfflineSourceSeparationUvrModelConfig {
  /** Path to the UVR ONNX model. */
  std::string model;
};

/**
 * @brief Source-separation model configuration.
 *
 * Configure exactly one model family (Spleeter or UVR).
 */
struct OfflineSourceSeparationModelConfig {
  /** Spleeter configuration. */
  OfflineSourceSeparationSpleeterModelConfig spleeter;
  /** UVR configuration. */
  OfflineSourceSeparationUvrModelConfig uvr;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Configuration for offline source separation. */
struct OfflineSourceSeparationConfig {
  /** Model configuration. */
  OfflineSourceSeparationModelConfig model;
};

/** @brief A single stem (output track) with one or more channels. */
struct SourceSeparationStem {
  /** samples[c] contains the sample array for channel c. */
  std::vector<std::vector<float>> samples;
};

/** @brief Output of a source-separation run. */
struct SourceSeparationOutput {
  /** Separated stems. */
  std::vector<SourceSeparationStem> stems;
  /** Sample rate in Hz. */
  int32_t sample_rate = 0;
};

/**
 * @brief Progress callback for offline source separation.
 *
 * Called as (num_processed_chunks, num_total_chunks). Return 0 to continue.
 * Return non-zero to stop early; Process() then returns an empty output.
 */
using OfflineSourceSeparationProgressCallback =
    std::function<int32_t(int32_t, int32_t)>;  // NOLINT

/** @brief RAII wrapper for offline source separation. */
class SHERPA_ONNX_API OfflineSourceSeparation
    : public MoveOnly<OfflineSourceSeparation,
                      SherpaOnnxOfflineSourceSeparation> {
 public:
  /** @brief Create an offline source separation engine. */
  static OfflineSourceSeparation Create(
      const OfflineSourceSeparationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineSourceSeparation *p) const;

  /**
   * @brief Run source separation on multi-channel audio.
   *
   * @param samples      samples[c] is a float array for channel c.
   * @param num_channels Number of input channels.
   * @param num_samples  Number of samples per channel.
   * @param sample_rate  Input sample rate in Hz.
   * @return Separated stems, or an empty output on error.
   */
  SourceSeparationOutput Process(const float *const *samples,
                                 int32_t num_channels, int32_t num_samples,
                                 int32_t sample_rate) const;

  /** @brief Run source separation with a progress callback. */
  SourceSeparationOutput Process(
      const float *const *samples, int32_t num_channels, int32_t num_samples,
      int32_t sample_rate,
      const OfflineSourceSeparationProgressCallback &callback) const;

  /** @brief Return the output sample rate. */
  int32_t GetOutputSampleRate() const;

  /** @brief Return the number of stems produced. */
  int32_t GetNumberOfStems() const;

 private:
  explicit OfflineSourceSeparation(const SherpaOnnxOfflineSourceSeparation *p);
};

// ============================================================================
// Spoken Language Identification
// ============================================================================

/** @brief Whisper model configuration for spoken language identification. */
struct SpokenLanguageIdentificationWhisperConfig {
  /** Whisper encoder model. */
  std::string encoder;
  /** Whisper decoder model. */
  std::string decoder;
  /** Optional tail padding in samples. */
  int32_t tail_paddings = 0;
};

/** @brief Configuration for spoken language identification. */
struct SpokenLanguageIdentificationConfig {
  /** Whisper model configuration. */
  SpokenLanguageIdentificationWhisperConfig whisper;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Result of spoken language identification. */
struct SpokenLanguageIdentificationResult {
  /** Predicted language code such as `"en"`, `"de"`, `"zh"`, or `"es"`. */
  std::string lang;
};

/** @brief RAII wrapper for spoken language identification. */
class SHERPA_ONNX_API SpokenLanguageIdentification
    : public MoveOnly<SpokenLanguageIdentification,
                      SherpaOnnxSpokenLanguageIdentification> {
 public:
  /** @brief Create a spoken language identifier. */
  static SpokenLanguageIdentification Create(
      const SpokenLanguageIdentificationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxSpokenLanguageIdentification *p) const;

  /** @brief Create an offline stream for identification. */
  OfflineStream CreateStream() const;

  /** @brief Run spoken language identification on a stream. */
  SpokenLanguageIdentificationResult Compute(const OfflineStream *s) const;

 private:
  explicit SpokenLanguageIdentification(
      const SherpaOnnxSpokenLanguageIdentification *p);
};

// ============================================================================
// Speaker Embedding Extractor
// ============================================================================

/** @brief Configuration for speaker embedding extraction. */
struct SpeakerEmbeddingExtractorConfig {
  /** Speaker embedding model file. */
  std::string model;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief RAII wrapper for speaker embedding extraction. */
class SHERPA_ONNX_API SpeakerEmbeddingExtractor
    : public MoveOnly<SpeakerEmbeddingExtractor,
                      SherpaOnnxSpeakerEmbeddingExtractor> {
 public:
  /** @brief Create a speaker embedding extractor. */
  static SpeakerEmbeddingExtractor Create(
      const SpeakerEmbeddingExtractorConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxSpeakerEmbeddingExtractor *p) const;

  /** @brief Return the embedding dimension. */
  int32_t Dim() const;

  /** @brief Create a stream for embedding extraction. */
  OnlineStream CreateStream() const;

  /** @brief Check whether enough audio has been provided. */
  bool IsReady(const OnlineStream *s) const;

  /** @brief Compute the embedding for a stream. */
  std::vector<float> ComputeEmbedding(const OnlineStream *s) const;

 private:
  explicit SpeakerEmbeddingExtractor(
      const SherpaOnnxSpeakerEmbeddingExtractor *p);
};

// ============================================================================
// Speaker Embedding Manager
// ============================================================================

/** @brief One speaker match returned by the best-matches API. */
struct SpeakerMatch {
  /** Similarity score. Larger means more similar. */
  float score;
  /** Speaker name. */
  std::string name;
};

/** @brief RAII wrapper for speaker embedding management. */
class SHERPA_ONNX_API SpeakerEmbeddingManager
    : public MoveOnly<SpeakerEmbeddingManager,
                      SherpaOnnxSpeakerEmbeddingManager> {
 public:
  /** @brief Create a speaker embedding manager. */
  static SpeakerEmbeddingManager Create(int32_t dim);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxSpeakerEmbeddingManager *p) const;

  /** @brief Add one enrollment embedding for a speaker. */
  bool Add(const std::string &name, const float *v) const;

  /** @brief Add multiple enrollment embeddings for one speaker. */
  bool AddList(const std::string &name, const float **v) const;

  /** @brief Add multiple enrollment embeddings packed in one flat array. */
  bool AddListFlattened(const std::string &name, const float *v,
                        int32_t n) const;

  /** @brief Remove a speaker from the manager. */
  bool Remove(const std::string &name) const;

  /** @brief Search for the best matching enrolled speaker. */
  std::string Search(const float *v, float threshold) const;

  /** @brief Return up to n best matches above a similarity threshold. */
  std::vector<SpeakerMatch> GetBestMatches(const float *v, float threshold,
                                           int32_t n) const;

  /** @brief Verify whether a query embedding matches a named speaker. */
  bool Verify(const std::string &name, const float *v, float threshold) const;

  /** @brief Check whether a speaker is enrolled. */
  bool Contains(const std::string &name) const;

  /** @brief Return the number of enrolled speakers. */
  int32_t NumSpeakers() const;

  /** @brief Return the embedding dimension. */
  int32_t Dim() const;

  /** @brief Return all enrolled speaker names. */
  std::vector<std::string> GetAllSpeakers() const;

  /** @brief Return a copy of the embedding of a speaker. Empty if missing. */
  std::vector<float> GetEmbedding(const std::string &name) const;

 private:
  explicit SpeakerEmbeddingManager(const SherpaOnnxSpeakerEmbeddingManager *p);
};

// ============================================================================
// Online Speaker Diarization
// ============================================================================

/** @brief Settings for a streaming diarization model. */
struct OnlineSpeakerDiarizationConfig {
  std::string model;
  /** Audio advanced per full step in ms, excluding lookahead. Zero selects
   * the model default. For Nemotron 3, latency_ms = chunk_size_ms + 80 *
   * right_context_frames. See @ref online_diarization for the four presets. */
  int32_t chunk_size_ms = 0;
  int32_t num_threads = 1;
  bool debug = false;
  std::string provider = "cpu";
};

/** @brief A copy of one block of speaker activity. */
struct OnlineSpeakerDiarizationResult {
  int64_t start_frame = 0;
  float frame_shift = 0;
  int32_t num_speaker_slots = 0;
  int32_t num_frames = 0;
  /** Packed activity, (num_speaker_slots + 7) / 8 bytes per frame.
   * Slot i uses bit i % 8 of byte i / 8, least significant bit first. */
  std::vector<uint8_t> speaker_activity;
};

/** @brief Streaming diarizer sharing one model across independent streams. */
class SHERPA_ONNX_API OnlineSpeakerDiarization
    : public MoveOnly<OnlineSpeakerDiarization,
                      SherpaOnnxOnlineSpeakerDiarization> {
 public:
  using MoveOnly::MoveOnly;
  /** @brief Create a diarizer. Check Get() for a null handle on failure. */
  static OnlineSpeakerDiarization Create(
      const OnlineSpeakerDiarizationConfig &config);
  void Destroy(const SherpaOnnxOnlineSpeakerDiarization *sd) const;
  /** @brief Return the required input sample rate in Hz. */
  int32_t GetSampleRate() const;
  /** @brief Create a stream for a new recording. Supply finite samples at
   * GetSampleRate(). Invalid packets are logged and discarded in full. */
  OnlineStream CreateStream() const;
  /** @brief Return true if a window can be decoded. */
  bool IsReady(const OnlineStream *stream) const;
  /** @brief Decode one ready window. */
  void DecodeStream(const OnlineStream *stream) const;
  /** @brief Copy the latest decoded block. */
  OnlineSpeakerDiarizationResult GetResult(const OnlineStream *stream) const;
  /** @brief Clear all state, including speaker slots and the frame index. */
  void Reset(const OnlineStream *stream) const;
};

// ============================================================================
// Offline Speaker Diarization
// ============================================================================

/** @brief Pyannote segmentation model configuration. */
struct OfflineSpeakerSegmentationPyannoteModelConfig {
  /** Segmentation model filename. */
  std::string model;
  /** Sliding-window shift as a fraction of the model window size. */
  float window_shift_ratio = 0.1f;
};

/** @brief Segmentation model configuration for offline speaker diarization. */
struct OfflineSpeakerSegmentationModelConfig {
  /** Pyannote segmentation model configuration. */
  OfflineSpeakerSegmentationPyannoteModelConfig pyannote;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Fast clustering configuration. */
struct FastClusteringConfig {
  /** Known number of speakers. If > 0, threshold-based clustering is bypassed.
   */
  int32_t num_clusters = 0;
  /** Distance threshold used when the number of speakers is unknown. */
  float threshold = 0.5;
  /** If true, each returned diarization segment carries a confidence value. */
  bool compute_confidence = false;
};

/** @brief Configuration for offline speaker diarization. */
struct OfflineSpeakerDiarizationConfig {
  /** Speaker segmentation model configuration. */
  OfflineSpeakerSegmentationModelConfig segmentation;
  /** Speaker embedding extractor configuration. */
  SpeakerEmbeddingExtractorConfig embedding;
  /** Clustering configuration. */
  FastClusteringConfig clustering;
  /** Segments shorter than this duration in seconds are discarded. */
  float min_duration_on = 0;
  /** Small gaps shorter than this duration in seconds may be merged. */
  float min_duration_off = 0;
};

/** @brief One diarization segment. */
struct OfflineSpeakerDiarizationSegment {
  /** Sentinel returned in 'confidence' when the value is unavailable */
  static constexpr float kUnavailableConfidence = -2.0f;

  /** Segment start time in seconds. */
  float start;
  /** Segment end time in seconds. */
  float end;
  /** Speaker label, typically an integer cluster ID. */
  int32_t speaker;
  /** Confidence value in [-1, 1] when clustering.compute_confidence is set on
   * the config. Otherwise equals kUnavailableConfidence.
   */
  float confidence = kUnavailableConfidence;
};

/**
 * @brief Progress callback for offline speaker diarization.
 *
 * Called as (num_processed_chunks, num_total_chunks). Return 0 to continue.
 * Return non-zero to stop early; Process() then returns no segments.
 */
using OfflineSpeakerDiarizationProgressCallback =
    std::function<int32_t(int32_t, int32_t)>;  // NOLINT

/** @brief RAII wrapper for offline speaker diarization. */
class SHERPA_ONNX_API OfflineSpeakerDiarization
    : public MoveOnly<OfflineSpeakerDiarization,
                      SherpaOnnxOfflineSpeakerDiarization> {
 public:
  /** @brief Create an offline speaker diarization pipeline. */
  static OfflineSpeakerDiarization Create(
      const OfflineSpeakerDiarizationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineSpeakerDiarization *p) const;

  /** @brief Return the expected input sample rate. */
  int32_t GetSampleRate() const;

  /** @brief Update clustering-related settings. */
  void SetConfig(const OfflineSpeakerDiarizationConfig &config) const;

  /** @brief Run offline speaker diarization. */
  std::vector<OfflineSpeakerDiarizationSegment> Process(const float *samples,
                                                        int32_t n) const;

  /** @brief Run offline speaker diarization with a progress callback. */
  std::vector<OfflineSpeakerDiarizationSegment> Process(
      const float *samples, int32_t n,
      const OfflineSpeakerDiarizationProgressCallback &callback) const;

 private:
  explicit OfflineSpeakerDiarization(
      const SherpaOnnxOfflineSpeakerDiarization *p);
};

// ============================================================================
// Offline Diacritization
// ============================================================================
/** @brief Offline diacritization model configuration. */
struct OfflineDiacritizationModelConfig {
  /** Encoder CATT model file. */
  std::string catt_encoder;
  /** Decoder CATT model file. */
  std::string catt_decoder;
  /** Number of inference threads. */
  int32_t num_threads = 1;
  /** Enable verbose debug logging. */
  bool debug = false;
  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";
};

/** @brief Configuration for offline diacritization. */
struct OfflineDiacritizationConfig {
  /** Model configuration. */
  OfflineDiacritizationModelConfig model;
};

/** @brief RAII wrapper for offline diacritization. */
class SHERPA_ONNX_API OfflineDiacritization
    : public MoveOnly<OfflineDiacritization, SherpaOnnxOfflineDiacritization> {
 public:
  /** @brief Create an offline diacritization model. */
  static OfflineDiacritization Create(
      const OfflineDiacritizationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineDiacritization *diacrt) const;

  /** @brief Add diacritics to a complete input text. */
  std::string AddDiacritics(const std::string &text) const;

 private:
  explicit OfflineDiacritization(const SherpaOnnxOfflineDiacritization *diacrt);
};

// ============================================================================
// Offline machine translation
// ============================================================================

/** @brief VoxNexus model files for offline machine translation. */
struct OfflineMachineTranslationVoxNexusModelConfig {
  /** Encoder ONNX model. */
  std::string encoder;

  /** Decoder ONNX model. */
  std::string decoder;

  /** Matching tokenizer.json file. */
  std::string tokenizer;
};

/** @brief Model and runtime settings for offline machine translation. */
struct OfflineMachineTranslationModelConfig {
  /** VoxNexus model files. */
  OfflineMachineTranslationVoxNexusModelConfig voxnexus;

  /** Number of ONNX Runtime threads. */
  int32_t num_threads = 1;

  /** Execution provider such as `"cpu"`. */
  std::string provider = "cpu";

  /** Enable verbose debug logging. */
  bool debug = false;
};

/** @brief Configuration for offline machine translation. */
struct OfflineMachineTranslationConfig {
  /** Model and runtime configuration. */
  OfflineMachineTranslationModelConfig model;

  /** Source language alias or model tag. */
  std::string source_language;

  /** Target language alias or model tag. */
  std::string target_language;

  /** Maximum encoder tokens per source chunk. */
  int32_t max_source_tokens = 64;

  /** Maximum generated decoder tokens per source chunk. */
  int32_t max_new_tokens = 128;

  /** Split long source text into chunks. */
  bool split_text = true;
};

/** @brief Result for one translated source chunk. */
struct OfflineTranslationChunkResult {
  /** Inclusive UTF-8 byte offset in the original source text. */
  int64_t source_begin = 0;

  /** Exclusive UTF-8 byte offset in the original source text. */
  int64_t source_end = 0;

  /** Source UTF-8 text for this chunk. */
  std::string source_text;

  /** Translated UTF-8 text for this chunk. */
  std::string text;

  /** Generated decoder token IDs. */
  std::vector<int64_t> token_ids;

  /** Number of encoder input tokens. */
  int64_t input_tokens = 0;

  /** Number of generated decoder tokens. */
  int64_t generated_tokens = 0;

  /** Reason generation ended. */
  std::string finish_reason;
};

/** @brief Complete result for one machine translation request. */
struct OfflineTranslationResult {
  /** Combined translated UTF-8 text. */
  std::string text;

  /** Resolved source language. */
  std::string source_language;

  /** Resolved target language. */
  std::string target_language;

  /** Results for successfully processed source chunks. */
  std::vector<OfflineTranslationChunkResult> chunks;

  /** Sum of encoder input tokens across chunks. */
  int64_t input_tokens = 0;

  /** Sum of generated decoder tokens across chunks. */
  int64_t generated_tokens = 0;

  /** True when the complete source text was translated. */
  bool complete = false;

  /** True when a callback stopped translation. */
  bool cancelled = false;

  /** Error description, or an empty string when there was no error. */
  std::string error;
};

/** @brief Called after each completed source chunk. Return zero to stop. */
using OfflineTranslationCallback =
    std::function<int32_t(const OfflineTranslationChunkResult &, float)>;

/** @brief RAII wrapper for an offline machine translation text stream. */
class SHERPA_ONNX_API OfflineTextStream
    : public MoveOnly<OfflineTextStream, SherpaOnnxOfflineTextStream> {
 public:
  /** @brief Replace the source text and clear the previous result. */
  void SetSourceText(const std::string &text) const;

  /** @brief Set a string-valued option for this request. */
  void SetOption(const std::string &key, const std::string &value) const;

  /** @brief Return whether a request option has been assigned. */
  bool HasOption(const std::string &key) const;

  /** @brief Return a request option, or an empty string when absent. */
  std::string GetOption(const std::string &key) const;

  /** @brief Return the result most recently produced for this stream. */
  OfflineTranslationResult GetResult() const;

  /** @brief Return the result as an indented JSON string. */
  std::string GetResultAsJson() const;

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineTextStream *p) const;

 private:
  explicit OfflineTextStream(const SherpaOnnxOfflineTextStream *p);

  friend class OfflineMachineTranslation;
};

/** @brief RAII wrapper for offline machine translation. */
class SHERPA_ONNX_API OfflineMachineTranslation
    : public MoveOnly<OfflineMachineTranslation,
                      SherpaOnnxOfflineMachineTranslation> {
 public:
  /** @brief Create an offline machine translation pipeline. */
  static OfflineMachineTranslation Create(
      const OfflineMachineTranslationConfig &config);

  /** @brief Destroy the wrapped C handle. */
  void Destroy(const SherpaOnnxOfflineMachineTranslation *p) const;

  /** @brief Create a stream for one translation request. */
  OfflineTextStream CreateStream() const;

  /** @brief Translate one stream and invoke the callback after each chunk. */
  void TranslateStream(
      const OfflineTextStream *stream,
      const OfflineTranslationCallback &callback = nullptr) const;

 private:
  explicit OfflineMachineTranslation(
      const SherpaOnnxOfflineMachineTranslation *p);
};

}  // namespace sherpa_onnx::cxx

#endif  // SHERPA_ONNX_C_API_CXX_API_H_
